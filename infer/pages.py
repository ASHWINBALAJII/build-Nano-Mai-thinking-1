"""
kv memory split into fixed size pages

every sequence owns a list of pages , token t of it lives in page t // size at row t % size.
page 0 is never handed out , padding rows in a batch point at it so they write somewhere harmless.

prefix sharing: when a page fills up it gets a key = hash(key of the page before , its tokens).
a new request walks its own keys and borrows any page that is already in the cache.
pages nobody holds go into an lru queue but keep their key , so they can still be borrowed
until they are recycled for something else.
"""
from collections import OrderedDict


class PagePool:
    def __init__(self, n_pages: int, size: int, share: bool = True):
        assert n_pages >= 2, "need at least one usable page (page 0 is reserved)"
        self.n_pages = n_pages
        self.size = size
        self.share = share
        self.refs = [0] * n_pages
        self.key_of = [None for _ in range(n_pages)]   # prefix key a page holds , if any
        self.by_key: dict[int, int] = {}
        # pages with refs == 0 , the first one is the first to be recycled
        self.idle: OrderedDict[int, None] = OrderedDict((p, None) for p in range(1, n_pages))

    @property
    def n_idle(self):
        return len(self.idle)

    def pages_for(self, n_tokens: int):
        return -(-n_tokens // self.size)

    def key(self, seq, i: int) -> int:
        # key of the i-th full page of seq , chained through every page before it
        while len(seq.keys) <= i:
            j = len(seq.keys)
            prev = seq.keys[-1] if seq.keys else None
            seq.keys.append(hash((prev, tuple(seq.ids[j * self.size:(j + 1) * self.size]))))
        return seq.keys[i]

    def lookup(self, seq) -> list[int]:
        # cached pages that match the start of seq. stops one token short of the end ,
        # the last token has to go through the model anyway so we get logits for it
        found = []
        for i in range((len(seq.ids) - 1) // self.size if self.share else 0):
            p = self.by_key.get(self.key(seq, i))
            if p is None:
                break
            found.append(p)
        return found

    def grow(self, seq, upto: int, borrow: list[int] = ()) -> bool:
        # make seq hold pages for its first `upto` tokens , borrowing `borrow` first.
        # all or nothing: if there arent enough idle pages nothing changes
        fresh = max(0, self.pages_for(upto) - len(seq.pages) - len(borrow))
        revived = sum(1 for p in borrow if self.refs[p] == 0)
        if fresh + revived > len(self.idle):
            return False
        for p in borrow:
            if self.refs[p] == 0:
                del self.idle[p]
            self.refs[p] += 1
            seq.pages.append(p)
        for _ in range(fresh):
            p, _ = self.idle.popitem(last=False)
            if self.key_of[p] is not None:     # it was still holding an old prefix , drop that
                del self.by_key[self.key_of[p]]
                self.key_of[p] = None
            self.refs[p] = 1
            seq.pages.append(p)
        return True

    def publish(self, seq):
        # offer seq's newly filled pages to everyone else
        full = seq.done_kv // self.size
        if self.share:
            for i in range(seq.n_pub, full):
                k, p = self.key(seq, i), seq.pages[i]
                if k not in self.by_key and self.key_of[p] is None:
                    self.by_key[k] = p
                    self.key_of[p] = k
        seq.n_pub = full

    def release(self, seq):
        # back to the idle queue , last page first so the start of a prefix outlives its end
        for p in reversed(seq.pages):
            self.refs[p] -= 1
            if self.refs[p] == 0:
                self.idle[p] = None
        seq.pages = []
        seq.n_pub = 0

    def forget_prefixes(self):
        # after new weights the cached k/v means nothing
        self.by_key.clear()
        self.key_of = [None for _ in range(self.n_pages)]
