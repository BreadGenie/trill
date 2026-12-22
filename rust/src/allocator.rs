use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;
use core::ptr;

const WASM_PAGE_SIZE: usize = 65536;
const MIN_ALIGN: usize = 16;
const HEADER_SIZE: usize = 16;

#[repr(C, align(16))]
struct BlockHeader {
    size: usize,
    next: *mut BlockHeader,
}

pub struct WasmFreeListAllocator {
    head: UnsafeCell<*mut BlockHeader>,
}

unsafe impl Sync for WasmFreeListAllocator {}

impl WasmFreeListAllocator {
    pub const fn new() -> Self {
        Self {
            head: UnsafeCell::new(ptr::null_mut()),
        }
    }

    #[inline]
    fn align_up(val: usize, align: usize) -> usize {
        (val + align - 1) & !(align - 1)
    }

    unsafe fn grow(&self, min_total: usize) -> *mut BlockHeader {
        let min_grow = min_total.max(16 * WASM_PAGE_SIZE);
        let pages = (min_grow + WASM_PAGE_SIZE - 1) / WASM_PAGE_SIZE;
        let prev_pages = core::arch::wasm32::memory_grow(0, pages);
        if prev_pages == usize::MAX {
            return ptr::null_mut();
        }
        let ptr = (prev_pages * WASM_PAGE_SIZE) as *mut BlockHeader;
        let total_bytes = pages * WASM_PAGE_SIZE;
        (*ptr).size = total_bytes;
        (*ptr).next = ptr::null_mut();
        ptr
    }

    unsafe fn insert_free(&self, block: *mut BlockHeader) {
        let head_ptr = self.head.get();
        let mut prev: *mut BlockHeader = ptr::null_mut();
        let mut cur = *head_ptr;

        while !cur.is_null() && cur < block {
            prev = cur;
            cur = (*cur).next;
        }

        (*block).next = cur;
        if prev.is_null() {
            *head_ptr = block;
        } else {
            (*prev).next = block;
        }

        if !cur.is_null() && (block as usize + (*block).size) == cur as usize {
            (*block).size += (*cur).size;
            (*block).next = (*cur).next;
        }

        if !prev.is_null() && (prev as usize + (*prev).size) == block as usize {
            (*prev).size += (*block).size;
            (*prev).next = (*block).next;
        }
    }
}

unsafe impl GlobalAlloc for WasmFreeListAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let align = layout.align().max(MIN_ALIGN);
        let payload_size = Self::align_up(layout.size().max(1), MIN_ALIGN);
        let needed = if align <= MIN_ALIGN {
            HEADER_SIZE + payload_size
        } else {
            HEADER_SIZE + payload_size + align
        };

        let head_ptr = self.head.get();
        let mut prev: *mut BlockHeader = ptr::null_mut();
        let mut cur = *head_ptr;

        while !cur.is_null() {
            if (*cur).size >= needed {
                let remaining = (*cur).size - needed;
                let alloc_block = cur;
                if remaining >= HEADER_SIZE + MIN_ALIGN {
                    let split = (cur as usize + needed) as *mut BlockHeader;
                    (*split).size = remaining;
                    (*split).next = (*cur).next;
                    (*alloc_block).size = needed;
                    if prev.is_null() {
                        *head_ptr = split;
                    } else {
                        (*prev).next = split;
                    }
                } else {
                    if prev.is_null() {
                        *head_ptr = (*cur).next;
                    } else {
                        (*prev).next = (*cur).next;
                    }
                }

                let raw_payload = alloc_block as usize + HEADER_SIZE;
                if align <= MIN_ALIGN {
                    (*alloc_block).next = alloc_block;
                    return raw_payload as *mut u8;
                }
                let aligned = Self::align_up(raw_payload, align);
                let backptr = (aligned - core::mem::size_of::<usize>()) as *mut usize;
                *backptr = alloc_block as usize;
                return aligned as *mut u8;
            }
            prev = cur;
            cur = (*cur).next;
        }

        let grown = self.grow(needed);
        if grown.is_null() {
            return ptr::null_mut();
        }
        self.insert_free(grown);
        self.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ptr.is_null() {
            return;
        }
        let align = layout.align().max(MIN_ALIGN);
        let block = if align <= MIN_ALIGN {
            (ptr as usize - HEADER_SIZE) as *mut BlockHeader
        } else {
            let backptr = (ptr as usize - core::mem::size_of::<usize>()) as *const usize;
            *backptr as *mut BlockHeader
        };
        self.insert_free(block);
    }
}
