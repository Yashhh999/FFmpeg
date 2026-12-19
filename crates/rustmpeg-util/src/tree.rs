//! `libavutil/tree.c` (release/9.1) port: the AVL tree container.
//!
//! The C implementation stores `void *elem` in heap nodes linked through raw
//! pointers. This port keeps the algorithm line for line but represents
//! pointers as `usize` indices into an arena owned by [`AVTree`]
//! ([`AV_TREE_NULL`] is `NULL`) and elements as an owned generic `E`.
//!
//! API mapping vs the C header:
//! * `av_tree_node_alloc()` -> [`AVTree::node_alloc`]; `av_free(node)` ->
//!   [`AVTree::node_free`].
//! * `av_tree_insert(&root, key, cmp, &next)` -> [`AVTree::insert`] with the
//!   same `tp`/`next` pointer-to-index arguments; `next` is an arena index,
//!   `AV_TREE_NULL` when unused.
//! * `av_tree_find(root, key, cmp, next)` -> [`AVTree::find`] returning an
//!   [`AVTreeFind`] (found element plus the predecessor/successor bounds the
//!   C `next[2]` output receives).
//! * `cmp` stays a C-style callback returning a negative/zero/positive `int`;
//!   in Rust it is `FnMut(&E, &E) -> i32` (first argument is the key, as
//!   documented in tree.h for `av_tree_find`).
//!
//! The duplicate-element bookkeeping (`key = t->elem = next_elem[i]`) clones
//! the element, hence the `E: Clone` bound; the C version aliases the
//! pointer instead.

/// `NULL` for tree node indices.
pub const AV_TREE_NULL: usize = usize::MAX;

/// `AVTreeNode`: one tree node. The C layout (`child[2]`, `elem`, `state`)
/// is preserved; `child` entries are arena indices or [`AV_TREE_NULL`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVTreeNode<E> {
    pub child: [usize; 2],
    pub elem: Option<E>,
    pub state: i32,
}

impl<E> AVTreeNode<E> {
    fn null() -> Self {
        Self {
            child: [AV_TREE_NULL; 2],
            elem: None,
            state: 0,
        }
    }
}

/// Arena owning every [`AVTreeNode`] of one tree.
#[derive(Debug, Clone)]
pub struct AVTree<E> {
    nodes: Vec<AVTreeNode<E>>,
    free: Vec<usize>,
}

/// Result of [`AVTree::find`]: the matching element (if any) and the
/// predecessor/successor bounds that the C `void *next[2]` output receives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AVTreeFind<'a, E> {
    pub elem: Option<&'a E>,
    /// C `next[0]`: previous element (largest element smaller than the key).
    pub prev: Option<&'a E>,
    /// C `next[1]`: next element (smallest element larger than the key).
    pub next: Option<&'a E>,
}

impl<E> Default for AVTree<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> AVTree<E> {
    /// An empty tree, equivalent to `AVTreeNode *root = NULL`.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
        }
    }

    /// `av_tree_node_alloc()`: allocate one zeroed node, returning its index.
    pub fn node_alloc(&mut self) -> usize {
        if let Some(i) = self.free.pop() {
            debug_assert!(self.nodes[i].elem.is_none()
                && self.nodes[i].child == [AV_TREE_NULL; 2]
                && self.nodes[i].state == 0);
            i
        } else {
            self.nodes.push(AVTreeNode::null());
            self.nodes.len() - 1
        }
    }

    /// `av_free(node)` for a node returned through `next` by a removal.
    pub fn node_free(&mut self, node: usize) {
        if node == AV_TREE_NULL {
            return;
        }
        self.nodes[node] = AVTreeNode::null();
        self.free.push(node);
    }

    /// Read access to a node (`NULL` yields `None`).
    pub fn node(&self, node: usize) -> Option<&AVTreeNode<E>> {
        if node == AV_TREE_NULL {
            None
        } else {
            Some(&self.nodes[node])
        }
    }

    /// Number of live (allocated) nodes in the arena.
    pub fn live_nodes(&self) -> usize {
        self.nodes.len() - self.free.len()
    }

    fn find_rec<'a>(
        &'a self,
        t: usize,
        key: &E,
        cmp: &mut dyn FnMut(&E, &E) -> i32,
        next: &mut [Option<&'a E>; 2],
    ) -> Option<&'a E> {
        if t == AV_TREE_NULL {
            return None;
        }
        let node = &self.nodes[t];
        let v = cmp(key, node.elem.as_ref().unwrap()) as u32;
        if v != 0 {
            if let Some(e) = node.elem.as_ref() {
                next[(v >> 31) as usize] = Some(e);
            }
            self.find_rec(node.child[((v >> 31) ^ 1) as usize], key, cmp, next)
        } else {
            let child = node.child;
            self.find_rec(child[0], key, cmp, next);
            self.find_rec(child[1], key, cmp, next);
            node.elem.as_ref()
        }
    }

    /// `av_tree_find()`: find `key`, filling the predecessor/successor bounds.
    pub fn find<'a>(
        &'a self,
        t: usize,
        key: &E,
        cmp: &mut dyn FnMut(&E, &E) -> i32,
    ) -> AVTreeFind<'a, E> {
        let mut next = [None, None];
        let elem = self.find_rec(t, key, cmp, &mut next);
        AVTreeFind {
            elem,
            prev: next[0],
            next: next[1],
        }
    }
}

impl<E: Clone> AVTree<E> {
    /// `av_tree_insert()`: insert `key` when `next` is a node, remove it when
    /// `next` is [`AV_TREE_NULL`]. `tp` is the root slot (or any subtree slot).
    ///
    /// Same return convention as C: `None` when an insertion/removal
    /// happened, otherwise the element that was already present (or `key`
    /// itself when a removal did not find it).
    pub fn insert(
        &mut self,
        tp: &mut usize,
        key: E,
        cmp: &mut dyn FnMut(&E, &E) -> i32,
        next: &mut usize,
    ) -> Option<E> {
        let t = *tp;
        if t == AV_TREE_NULL {
            *tp = *next;
            *next = AV_TREE_NULL;
            if *tp != AV_TREE_NULL {
                self.nodes[*tp].elem = Some(key);
                None
            } else {
                Some(key)
            }
        } else {
            let mut key = key;
            let mut v = cmp(self.nodes[t].elem.as_ref().unwrap(), &key) as u32;
            if v == 0 {
                if *next != AV_TREE_NULL {
                    return self.nodes[t].elem.clone();
                } else if self.nodes[t].child[0] != AV_TREE_NULL
                    || self.nodes[t].child[1] != AV_TREE_NULL
                {
                    let i = (self.nodes[t].child[0] == AV_TREE_NULL) as usize;
                    let mut next_elem: [Option<E>; 2] = [None, None];
                    {
                        let mut next_ref: [Option<&E>; 2] = [None, None];
                        let c = self.nodes[t].child[i];
                        self.find_rec(c, &key, cmp, &mut next_ref);
                        next_elem[0] = next_ref[0].cloned();
                        next_elem[1] = next_ref[1].cloned();
                    }
                    key = next_elem[i].take().unwrap();
                    self.nodes[t].elem = Some(key.clone());
                    v = (i as u32).wrapping_neg();
                } else {
                    *next = t;
                    *tp = AV_TREE_NULL;
                    return None;
                }
            }
            let child_idx = (v >> 31) as usize;
            let mut child = self.nodes[t].child[child_idx];
            let ret = self.insert(&mut child, key.clone(), cmp, next);
            self.nodes[t].child[child_idx] = child;

            if ret.is_none() {
                let i = ((v >> 31) ^ (*next != AV_TREE_NULL) as u32) as usize;
                let child = self.nodes[t].child[i];
                self.nodes[t].state += 2 * i as i32 - 1;

                if self.nodes[t].state & 1 == 0 && self.nodes[t].state != 0 {
                    let tstate = self.nodes[t].state;
                    if self.nodes[child].state * 2 == -tstate {
                        // Double rotation (the `rotate(child, i ^ 1); rotate(tp, i)`
                        // pair in the C comment).
                        let nr = self.nodes[child].child[i ^ 1];
                        self.nodes[child].child[i ^ 1] = self.nodes[nr].child[i];
                        self.nodes[nr].child[i] = child;
                        self.nodes[t].child[i] = self.nodes[nr].child[i ^ 1];
                        self.nodes[nr].child[i ^ 1] = t;
                        *tp = nr;

                        let st = self.nodes[nr].state;
                        let c0 = self.nodes[nr].child[0];
                        let c1 = self.nodes[nr].child[1];
                        self.nodes[c0].state = -((st > 0) as i32);
                        self.nodes[c1].state = (st < 0) as i32;
                        self.nodes[nr].state = 0;
                    } else {
                        // Single rotation.
                        let c = child;
                        let tmp = self.nodes[c].child[i ^ 1];
                        self.nodes[c].child[i ^ 1] = t;
                        self.nodes[t].child[i] = tmp;
                        *tp = c;

                        if self.nodes[c].state != 0 {
                            self.nodes[t].state = 0;
                        } else {
                            self.nodes[t].state >>= 1;
                        }
                        self.nodes[c].state = -self.nodes[t].state;
                    }
                }

                if (self.nodes[*tp].state == 0) ^ (*next != AV_TREE_NULL) {
                    return Some(key);
                }
            }

            ret
        }
    }

    /// `av_tree_destroy()`: free the subtree rooted at `t`.
    pub fn destroy(&mut self, t: usize) {
        if t != AV_TREE_NULL {
            let child = self.nodes[t].child;
            self.destroy(child[0]);
            self.destroy(child[1]);
            self.node_free(t);
        }
    }

    /// `av_tree_enumerate()`: apply `enu` to every element in the range
    /// described by `cmp` (`None` means the whole tree).
    pub fn enumerate<O>(
        &self,
        t: usize,
        opaque: &mut O,
        cmp: Option<&mut dyn FnMut(&mut O, &E) -> i32>,
        enu: &mut dyn FnMut(&mut O, &E),
    ) {
        match cmp {
            Some(f) => self.enumerate_cmp(t, opaque, f, enu),
            None => self.enumerate_cmp(t, opaque, &mut |_, _| 0, enu),
        }
    }

    fn enumerate_cmp<O>(
        &self,
        t: usize,
        opaque: &mut O,
        cmp: &mut dyn FnMut(&mut O, &E) -> i32,
        enu: &mut dyn FnMut(&mut O, &E),
    ) {
        if t == AV_TREE_NULL {
            return;
        }
        let child = self.nodes[t].child;
        let elem = self.nodes[t].elem.as_ref().unwrap();
        let v = cmp(opaque, elem);
        if v >= 0 {
            self.enumerate_cmp(child[0], opaque, cmp, enu);
        }
        if v == 0 {
            enu(opaque, elem);
        }
        if v <= 0 {
            self.enumerate_cmp(child[1], opaque, cmp, enu);
        }
    }
}
