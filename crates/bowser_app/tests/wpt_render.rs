//! End-to-end WPT driver check against the real `bowser` binary.
//!
//! Serves the fixture pages under `tests/fixtures/wpt` over the std-only
//! [`FixtureServer`](bowser_app::wpt_driver::FixtureServer) (no external
//! network), renders each through the real headless pipeline (navigate ->
//! layout -> `render_to_rgba` in the `bowser` binary), and asserts render
//! success. For flat-color CSS shapes, every RGBA pixel is checked against
//! independent browser geometry. Text and fallback controls use channel
//! checks where their precise rasterization is implementation-dependent.
//!
//! Fixture groups: solid fills (`solid_*`, `split`), the box model
//! (`box_padding`, `box_margin`, `box_border`), text (`text_basic`,
//! `text_colored`), replaced images (`img_placeholder*`), form controls
//! (`form_button`, `form_input`), and tables (`table_cells`,
//! `table_bordered`).

use std::path::PathBuf;
use std::time::Duration;

use bowser_app::wpt_driver::{BowserDriver, average_color, is_blank_canvas};
use bowser_wpt::driver::{BrowserDriver, Screenshot, Viewport};

/// The fixtures have no CSS reset. An oversized child of the UA's 8px
/// body margin is clipped at the **viewport**, not at the body content edge.
const VIEWPORT: Viewport = Viewport {
    width: 160,
    height: 120,
};

/// Per-channel slack when comparing the frame's average color against a
/// fixture's expected solid color. The pipeline works in f32 and rounds
/// when rasterizing, so off-by-a-few is normal; anything larger means the
/// wrong color was painted.
const COLOR_SLACK: u8 = 8;

/// Driver pointed at the real `bowser` binary under test, serving
/// `tests/fixtures/wpt`.
fn driver() -> BowserDriver {
    let exe = PathBuf::from(env!("CARGO_BIN_EXE_bowser"));
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wpt");
    assert!(
        fixtures.is_dir(),
        "fixture dir missing: {}",
        fixtures.display()
    );
    let mut d = BowserDriver::new(exe, &fixtures).expect("fixture server failed to start");
    // Cold GPU init (shader compile, adapter probing) can be slow; the
    // driver default is 60s, keep it generous here too.
    d.render_timeout = Duration::from_secs(120);
    d
}

/// Render `page` and assert the frame is sane: exact byte count, not a
/// blank canvas, average RGB within `COLOR_SLACK` of `expected`, opaque.
fn assert_renders_with_color(name: &str, page: &str, expected: [u8; 3]) {
    let shot = render_page(name, page);
    let avg = average_color(&shot);
    for (i, (got, want)) in avg[..3].iter().zip(expected.iter()).enumerate() {
        assert!(
            got.abs_diff(*want) <= COLOR_SLACK,
            "{name}: channel {i} average {got} not within {COLOR_SLACK} of {want} (avg={avg:?})"
        );
    }
    assert_eq!(avg[3], 255, "{name}: expected a fully opaque frame");
}

// Opaque, integer CSS border boxes measured on the unmodified fixtures in
// Chromium 148 and Firefox 150, 160x120 CSS px, DPR 1. Both engines agree
// byte-for-byte. Keep the un-clipped geometry here (back to front), not
// averages: translating a colored child can leave every channel sum intact.
type Rgb = [u8; 3];
const RED: Rgb = [255, 0, 0];
const BLUE: Rgb = [0, 0, 255];
const WHITE: Rgb = [255; 3];

fn assert_boxes(name: &str, boxes: &[(usize, usize, usize, usize, Rgb)]) {
    let shot = render_page(name, &format!("/{name}.html"));
    let width = shot.width as usize;
    for (i, pixel) in shot.rgba.chunks_exact(4).enumerate() {
        let (x, y) = (i % width, i / width);
        let [r, g, b] = boxes
            .iter()
            .rev()
            .find_map(|&(left, top, w, h, color)| {
                ((left..left + w).contains(&x) && (top..top + h).contains(&y)).then_some(color)
            })
            .unwrap_or(WHITE);
        assert_eq!(pixel, [r, g, b, 255], "{name}: pixel ({x}, {y})");
    }
}

#[test]
fn renders_solid_red_fixture() {
    assert_boxes("solid_red", &[(8, 8, 160, 120, RED)]);
}

#[test]
fn renders_solid_blue_fixture() {
    assert_boxes("solid_blue", &[(8, 8, 160, 120, BLUE)]);
}

#[test]
fn renders_split_fixture() {
    assert_boxes("split", &[(8, 8, 160, 60, RED), (8, 68, 160, 60, BLUE)]);
}

// --- Box model -----------------------------------------------------------

#[test]
fn renders_box_padding() {
    // Padding adds 20px on every side of the 160x120 content box.
    assert_boxes(
        "box_padding",
        &[(8, 8, 200, 160, RED), (28, 28, 120, 80, BLUE)],
    );
}

#[test]
fn renders_box_margin() {
    // A 100x60 red box contributes 6,000 pixels on a white canvas.
    assert_renders_with_color("box_margin", "/box_margin.html", [255, 175, 175]);
}

#[test]
fn renders_box_border() {
    // 20px border expands the content box, just like the padding case.
    assert_boxes(
        "box_border",
        &[(8, 8, 200, 160, BLUE), (28, 28, 160, 120, RED)],
    );
}

// --- Text ----------------------------------------------------------------

/// Render `page` and return the frame; the test fails on render error.
fn render_page(name: &str, page: &str) -> Screenshot {
    let d = driver();
    let url = format!("{}{page}", d.server_base);
    let shot = d
        .render(&url, VIEWPORT)
        .unwrap_or_else(|e| panic!("{name}: render of {url} failed: {e}"));
    assert_eq!(
        (shot.width, shot.height),
        (VIEWPORT.width, VIEWPORT.height),
        "{name}: dimensions"
    );
    assert_eq!(
        shot.rgba.len(),
        VIEWPORT.width as usize * VIEWPORT.height as usize * 4,
        "{name}: byte count"
    );
    assert!(
        !is_blank_canvas(&shot),
        "{name}: rendered a blank (all-white) canvas"
    );
    shot
}

#[test]
fn renders_text_basic() {
    // 100px black "X" on a white 160x120 div: the glyph coverage must
    // pull every channel visibly below white. (Exact glyph pixels differ
    // between the GPU and CPU rasterizers, so this asserts darkening
    // rather than an exact average.)
    let shot = render_page("text_basic", "/text_basic.html");
    let avg = average_color(&shot);
    for (i, c) in avg[..3].iter().enumerate() {
        assert!(
            *c <= 250,
            "text_basic: channel {i} average {c} is too close to white; text did not paint (avg={avg:?})"
        );
    }
    assert_eq!(avg[3], 255, "text_basic: expected a fully opaque frame");
}

#[test]
fn renders_text_colored() {
    // 100px red "X" on white: every pixel keeps R=255 (red and white
    // both have full red, including antialiased edges), while the glyph
    // coverage pulls green and blue down.
    let shot = render_page("text_colored", "/text_colored.html");
    let avg = average_color(&shot);
    assert!(
        avg[0].abs_diff(255) <= 2,
        "text_colored: red channel average {} should stay ~255 (avg={avg:?})",
        avg[0]
    );
    for (i, c) in avg[1..3].iter().enumerate() {
        assert!(
            *c <= 250,
            "text_colored: channel {} average {c} is too close to white; text did not paint (avg={avg:?})",
            i + 1
        );
    }
    assert_eq!(avg[3], 255, "text_colored: expected a fully opaque frame");
}

// --- Images --------------------------------------------------------------
// `<img>` with an unresolvable src paints the gray (200,200,200)
// placeholder box (see `bowser_paint::display_list`); the headless
// pipeline has no image loading, so `missing.png` never resolves.

#[test]
fn renders_img_placeholder() {
    // 160x120 placeholder: the whole frame is placeholder gray.
    assert_renders_with_color("img_placeholder", "/img_placeholder.html", [200, 200, 200]);
}

#[test]
fn renders_img_placeholder_small() {
    // 80x60 placeholder at the origin (4800 px gray), white elsewhere:
    // (4800*200 + 14400*255) / 19200 = 241.25 -> 241.
    assert_renders_with_color(
        "img_placeholder_small",
        "/img_placeholder_small.html",
        [241, 241, 241],
    );
}

// --- Forms ---------------------------------------------------------------

#[test]
fn renders_form_button() {
    assert_boxes("form_button", &[(8, 8, 160, 120, [0, 128, 0])]);
}

#[test]
fn renders_form_input() {
    // A 100x40 yellow input at the origin (4000 px), white elsewhere:
    // blue channel (15200*255)/19200 = 201.9 -> 201.
    assert_renders_with_color("form_input", "/form_input.html", [255, 255, 201]);
}

// --- Tables --------------------------------------------------------------
// These are quirks-mode tables: width includes the border. The browser
// leaves 2px of transparent spacing at the edges and between the rows.
// Both tables are 160x126 including spacing, not two flush block boxes.

#[test]
fn renders_table_cells() {
    assert_boxes(
        "table_cells",
        &[(10, 10, 156, 60, RED), (10, 72, 156, 60, BLUE)],
    );
}

#[test]
fn renders_table_bordered() {
    assert_boxes(
        "table_bordered",
        &[
            (8, 8, 160, 126, [0; 3]),
            (18, 18, 140, 106, WHITE),
            (20, 20, 136, 50, RED),
            (20, 72, 136, 50, BLUE),
        ],
    );
}
