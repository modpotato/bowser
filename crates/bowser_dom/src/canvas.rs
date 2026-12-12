//! Backing stores are document state, not attributes or JS wrapper state.
//! Resizing resets the bitmap; cloning a node doesn't clone its pixels.
use super::{Document, Namespace, NodeId, NodeKind};

const STORE_LIMIT: usize = 64 * 1024 * 1024;

impl Document {
    /// HTML canvas bitmap size (independent of CSS display size).
    pub fn canvas_size(&self, node: NodeId) -> Option<(u32, u32)> {
        if !matches!(self.kind(node), NodeKind::Element(el)
            if el.namespace == Namespace::Html && el.tag_name == "canvas")
        {
            return None;
        }
        let size = |attr, default| {
            self.get_attribute(node, attr)
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&n| n <= i32::MAX as u32)
                .unwrap_or(default)
        };
        Some((size("width", 300), size("height", 150)))
    }

    /// Unallocated stores are transparent. The caller must not assume they
    /// contain pixels merely because a 2D context has been requested.
    pub fn canvas_pixels(&self, node: NodeId) -> Option<&[u8]> {
        self.canvas_buffers.get(&node).map(Vec::as_slice)
    }

    /// Allocate lazily and invalidate the paint output. The document-wide
    /// byte budget includes detached elements as the arena retains them.
    pub fn canvas_pixels_mut(&mut self, node: NodeId) -> Option<&mut [u8]> {
        let (width, height) = self.canvas_size(node)?;
        if !self.canvas_buffers.contains_key(&node) {
            let len = (width as usize)
                .checked_mul(height as usize)?
                .checked_mul(4)?;
            if len == 0 || len > STORE_LIMIT - self.canvas_bytes {
                return None;
            }
            self.canvas_buffers.insert(node, vec![0; len]);
            self.canvas_bytes += len;
        }
        self.mark_dirty_and_shadow_host(node, false);
        self.canvas_buffers.get_mut(&node).map(Vec::as_mut_slice)
    }

    pub(super) fn reset_canvas_dimension(&mut self, node: NodeId, name: &str) {
        if (name.eq_ignore_ascii_case("width") || name.eq_ignore_ascii_case("height"))
            && let Some(old) = self.canvas_buffers.remove(&node)
        {
            self.canvas_bytes -= old.len();
            self.mark_dirty_and_shadow_host(node, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmap_lifetime_follows_html_dimensions() {
        let mut doc = Document::new();
        let other = doc.create_element("div");
        assert!(doc.canvas_pixels_mut(other).is_none());
        let canvas = doc.create_element("canvas");
        assert_eq!(doc.canvas_size(canvas), Some((300, 150)));
        doc.set_attribute(canvas, "width", "10");
        doc.canvas_pixels_mut(canvas).unwrap()[0] = 42;
        doc.remove_attribute(canvas, "height"); // absent: no resize
        assert_eq!(doc.canvas_pixels(canvas).unwrap()[0], 42);
        doc.set_attribute(canvas, "width", "10"); // same width still clears
        assert_eq!(doc.canvas_bytes, 0);
        assert_eq!(doc.canvas_pixels_mut(canvas).unwrap()[0], 0);
        doc.remove_attribute(canvas, "width");
        assert_eq!(doc.canvas_size(canvas), Some((300, 150)));
        assert!(doc.canvas_pixels(canvas).is_none());
        doc.set_attribute(canvas, "width", "0");
        assert!(doc.canvas_pixels_mut(canvas).is_none());
    }
}
