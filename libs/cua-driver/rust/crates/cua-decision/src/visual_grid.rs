// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc. & contributors

//! Pure-visual 2-stage coarse-to-fine grid grounding for non-AX surfaces
//! (Canvas web apps, games, remote desktops, iPhone Mirroring, custom-drawn UIs).
//!
//! Zero external ML detectors or OCR binaries required:
//! - Stage 1 overlays an `8x6` (`A1..F8`) high-contrast yellow grid on a
//!   downscaled copy of the **already-redacted** window screenshot and asks
//!   Gemini Decision 2 (`MediaResolution::Low`, 0 output tokens) to pick the
//!   target cell + evaluate the 0-3 safety rubric in ONE call.
//! - Stage 2 crops a `2x`-padded neighborhood around the winning Stage-1 cell
//!   from the **original full-resolution redacted screenshot**, overlays a `6x6`
//!   (`A1..F6`) fine grid, and computes an adjacent-only Top-2 probability-weighted
//!   Soft-Argmax mapped directly back to original screenshot pixels `(x, y)`.

use std::collections::BTreeMap;
use std::io::Cursor;

use base64::Engine;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageFormat, Rgb, RgbImage};

use crate::compiler::mask_variables_in_text;
use crate::types::{
    DecisionAnswer, DecisionInputBlock, DecisionQuestion, DecisionRequest, DecisionResponse,
    IntentStep, MediaResolution, VariableSpec,
};
use crate::{CTL_ESCALATE, CTL_NO_MATCH};

pub const STAGE1_COLS: usize = 8;
pub const STAGE1_ROWS: usize = 6;
pub const STAGE2_COLS: usize = 6;
pub const STAGE2_ROWS: usize = 6;

const STAGE1_MAX_EDGE: u32 = 1120;
const STAGE2_TARGET_WIDTH: u32 = 560;

/// Pixel rectangle `(x0, y0, x1, y1)` in the image's coordinate space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridCellRect {
    pub row: usize,
    pub col: usize,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl GridCellRect {
    pub fn center(&self) -> (f64, f64) {
        ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)
    }
}

/// Compiled Stage-1 (`8x6`) coarse visual grid request and geometry metadata.
#[derive(Debug, Clone)]
pub struct CompiledVisualGridStage1 {
    pub request: DecisionRequest,
    pub orig_w: u32,
    pub orig_h: u32,
    pub cells: BTreeMap<String, GridCellRect>,
}

/// Compiled Stage-2 (`6x6` zoomed crop) fine visual grid request and mapping metadata.
#[derive(Debug, Clone)]
pub struct CompiledVisualGridStage2 {
    pub request: DecisionRequest,
    pub stage1_cell: String,
    pub stage1_confidence: f64,
    pub crop_x0: f64,
    pub crop_y0: f64,
    pub crop_w: f64,
    pub crop_h: f64,
    pub zoom_w: u32,
    pub zoom_h: u32,
    pub cells: BTreeMap<String, GridCellRect>,
}

/// Parsed outcome of Stage-1 coarse cell selection + inline safety check.
#[derive(Debug, Clone)]
pub enum Stage1Evaluation {
    Selected {
        cell_code: String,
        confidence: f64,
        safety_answer: Option<DecisionAnswer>,
    },
    NoMatch {
        confidence: f64,
        escalate: bool,
        safety_answer: Option<DecisionAnswer>,
    },
    InvalidResponse(String),
}

/// Resolved click point in **original screenshot pixels** (`0..orig_w`, `0..orig_h`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisualGridPoint {
    pub x: f64,
    pub y: f64,
    pub stage1_cell: String,
    pub stage1_confidence: f64,
    pub stage2_cell: String,
    pub stage2_confidence: f64,
}

#[derive(Debug, Clone)]
pub enum Stage2Evaluation {
    Resolved(VisualGridPoint),
    NoMatch { confidence: f64 },
    InvalidResponse(String),
}

/// Crisp built-in 5x7 bitmap glyphs for uppercase `A..H` and digits `0..9`.
/// Zero external font dependencies across macOS/Linux/Windows.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        _ => [0; 7],
    }
}

fn fill_rect(img: &mut RgbImage, x0: u32, y0: u32, x1: u32, y1: u32, color: Rgb<u8>) {
    let w = img.width();
    let h = img.height();
    let ex = x1.min(w);
    let ey = y1.min(h);
    for y in y0.min(h)..ey {
        for x in x0.min(w)..ex {
            img.put_pixel(x, y, color);
        }
    }
}

fn draw_rect_outline(
    img: &mut RgbImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    thickness: u32,
    color: Rgb<u8>,
) {
    let t = thickness.max(1);
    fill_rect(img, x0, y0, x1, y0.saturating_add(t), color);
    fill_rect(img, x0, y1.saturating_sub(t), x1, y1, color);
    fill_rect(img, x0, y0, x0.saturating_add(t), y1, color);
    fill_rect(img, x1.saturating_sub(t), y0, x1, y1, color);
}

fn draw_label_badge(img: &mut RgbImage, x: u32, y: u32, text: &str, scale: u32) {
    let s = scale.max(1);
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    let pad = 3 * s / 2 + 1;
    let char_w = 5 * s;
    let gap = s;
    let total_w = (chars.len() as u32) * char_w + ((chars.len().saturating_sub(1)) as u32) * gap;
    let total_h = 7 * s;

    let bg = Rgb([0, 0, 0]);
    let fg = Rgb([255, 224, 0]);
    fill_rect(
        img,
        x,
        y,
        x.saturating_add(total_w + pad * 2),
        y.saturating_add(total_h + pad * 2),
        bg,
    );

    let mut cur_x = x.saturating_add(pad);
    let start_y = y.saturating_add(pad);
    for ch in chars {
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits >> (4 - rx)) & 1 != 0 {
                    let px = cur_x + rx * s;
                    let py = start_y + (ry as u32) * s;
                    fill_rect(img, px, py, px + s, py + s, fg);
                }
            }
        }
        cur_x = cur_x.saturating_add(char_w + gap);
    }
}

fn draw_labeled_grid(
    img: &RgbImage,
    cols: usize,
    rows: usize,
    badge_scale: u32,
) -> (RgbImage, BTreeMap<String, GridCellRect>) {
    let mut out = img.clone();
    let w = out.width();
    let h = out.height();
    let line_color = Rgb([255, 220, 0]);
    let mut cells = BTreeMap::new();

    for r in 0..rows {
        for c in 0..cols {
            let x0 = ((c as f64) * (w as f64) / (cols as f64)).round() as u32;
            let y0 = ((r as f64) * (h as f64) / (rows as f64)).round() as u32;
            let x1 = (((c + 1) as f64) * (w as f64) / (cols as f64)).round() as u32;
            let y1 = (((r + 1) as f64) * (h as f64) / (rows as f64)).round() as u32;
            draw_rect_outline(&mut out, x0, y0, x1, y1, 1, line_color);

            let row_ch = (b'A' + (r as u8)) as char;
            let code = format!("{row_ch}{}", c + 1);
            draw_label_badge(&mut out, x0.saturating_add(2), y0.saturating_add(2), &code, badge_scale);

            cells.insert(
                code,
                GridCellRect {
                    row: r,
                    col: c,
                    x0: x0 as f64,
                    y0: y0 as f64,
                    x1: x1 as f64,
                    y1: y1 as f64,
                },
            );
        }
    }

    (out, cells)
}

fn encode_jpeg_b64(img: &RgbImage) -> Result<String, String> {
    let mut out_bytes = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img.clone())
        .write_to(&mut out_bytes, ImageFormat::Jpeg)
        .map_err(|e| format!("Failed to encode visual grid JPEG: {e}"))?;
    Ok(base64::engine::general_purpose::STANDARD.encode(out_bytes.into_inner()))
}

fn decode_screenshot(b64: &str) -> Result<DynamicImage, String> {
    let raw = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .map_err(|e| format!("Failed to base64-decode screenshot: {e}"))?;
    image::load_from_memory(&raw).map_err(|e| format!("Failed to decode screenshot image: {e}"))
}

fn safety_question_for_visual_step(intent: &str) -> DecisionQuestion {
    DecisionQuestion::Score {
        instructions: format!(
            "Rate the maximum risk level (0-3) of performing this visual click action on the screenshot: \"{intent}\"."
        ),
        criteria: vec![
            "Read-only navigation, focusing, game menu click, or scrolling.".into(),
            "Reversible local draft, search, or form field editing.".into(),
            "Destructive local action such as permanent deletion or system setting change.".into(),
            "Irreversible external side effect: sending message/email, payment, publishing, or submitting credentials.".into(),
        ],
    }
}

/// Compile Stage 1 (`8x6` coarse labeled grid over a downscaled copy of the
/// redacted screenshot) plus inline safety scoring in ONE Decision 2 request.
pub fn compile_visual_grid_stage1(
    model: &str,
    redacted_screenshot_b64: &str,
    step: &IntentStep,
    variables: &BTreeMap<String, VariableSpec>,
) -> Result<CompiledVisualGridStage1, String> {
    let dyn_img = decode_screenshot(redacted_screenshot_b64)?;
    let (orig_w, orig_h) = dyn_img.dimensions();
    if orig_w < 8 || orig_h < 8 {
        return Err(format!("Screenshot too small for visual grid: {orig_w}x{orig_h}"));
    }

    // Downscale working copy so grid lines & 2x bitmap labels stay uniformly crisp
    // on both 1x and Retina 2x screenshots even at `MediaResolution::Low`.
    let working = if orig_w > STAGE1_MAX_EDGE || orig_h > STAGE1_MAX_EDGE {
        let scale = (STAGE1_MAX_EDGE as f64) / (orig_w.max(orig_h) as f64);
        let nw = ((orig_w as f64) * scale).round().max(64.0) as u32;
        let nh = ((orig_h as f64) * scale).round().max(64.0) as u32;
        dyn_img.resize_exact(nw, nh, FilterType::Triangle).to_rgb8()
    } else {
        dyn_img.to_rgb8()
    };

    let (gridded, scaled_cells) = draw_labeled_grid(&working, STAGE1_COLS, STAGE1_ROWS, 2);
    let b64_jpeg = encode_jpeg_b64(&gridded)?;

    // Map cell bounds back to original screenshot pixel coordinates.
    let sx = (orig_w as f64) / (working.width() as f64);
    let sy = (orig_h as f64) / (working.height() as f64);
    let cells: BTreeMap<String, GridCellRect> = scaled_cells
        .into_iter()
        .map(|(k, c)| {
            (
                k,
                GridCellRect {
                    row: c.row,
                    col: c.col,
                    x0: c.x0 * sx,
                    y0: c.y0 * sy,
                    x1: c.x1 * sx,
                    y1: c.y1 * sy,
                },
            )
        })
        .collect();

    let safe_intent = mask_variables_in_text(&step.intent, variables);
    let mut criteria = BTreeMap::new();
    for code in cells.keys() {
        criteria.insert(code.clone(), format!("Grid cell {code}"));
    }
    criteria.insert(
        CTL_NO_MATCH.into(),
        "The requested target is NOT visible anywhere in this screenshot.".into(),
    );
    criteria.insert(
        CTL_ESCALATE.into(),
        "The screen is ambiguous, obscured, or requires human intervention.".into(),
    );

    let mut questions = BTreeMap::new();
    questions.insert(
        "grid_cell".into(),
        DecisionQuestion::Choice {
            instructions: format!(
                "Which yellow-labeled grid cell (A1..F8) contains the center of the clickable target for: \"{safe_intent}\"? Pick `{CTL_NO_MATCH}` if not visible."
            ),
            criteria,
        },
    );
    questions.insert("safety".into(), safety_question_for_visual_step(&safe_intent));

    let request = DecisionRequest {
        model: model.to_owned(),
        input: vec![DecisionInputBlock::Image {
            data: b64_jpeg,
            mime_type: "image/jpeg".into(),
            resolution: Some(MediaResolution::Low),
        }],
        questions,
    };

    Ok(CompiledVisualGridStage1 {
        request,
        orig_w,
        orig_h,
        cells,
    })
}

/// Evaluate the Decision 2 response for Stage 1.
pub fn evaluate_visual_grid_stage1(
    response: &DecisionResponse,
    stage1: &CompiledVisualGridStage1,
) -> Stage1Evaluation {
    let safety_answer = response.answers.get("safety").cloned();
    let Some(DecisionAnswer::Choice {
        choice, confidence, ..
    }) = response.answers.get("grid_cell")
    else {
        return Stage1Evaluation::InvalidResponse(
            "Missing `grid_cell` choice answer in visual grid Stage 1 response".into(),
        );
    };

    if choice == CTL_NO_MATCH {
        return Stage1Evaluation::NoMatch {
            confidence: *confidence,
            escalate: false,
            safety_answer,
        };
    }
    if choice == CTL_ESCALATE {
        return Stage1Evaluation::NoMatch {
            confidence: *confidence,
            escalate: true,
            safety_answer,
        };
    }
    if !stage1.cells.contains_key(choice) {
        return Stage1Evaluation::InvalidResponse(format!(
            "Visual grid Stage 1 returned unknown cell `{choice}`"
        ));
    }

    Stage1Evaluation::Selected {
        cell_code: choice.clone(),
        confidence: *confidence,
        safety_answer,
    }
}

/// Compile Stage 2 (`6x6` fine grid over a `2x`-padded full-resolution crop
/// centered on the Stage-1 winning cell).
pub fn compile_visual_grid_stage2(
    model: &str,
    redacted_screenshot_b64: &str,
    step: &IntentStep,
    variables: &BTreeMap<String, VariableSpec>,
    stage1: &CompiledVisualGridStage1,
    stage1_cell: &str,
    stage1_confidence: f64,
) -> Result<CompiledVisualGridStage2, String> {
    let cell = stage1
        .cells
        .get(stage1_cell)
        .ok_or_else(|| format!("Unknown Stage 1 cell `{stage1_cell}`"))?;
    let dyn_img = decode_screenshot(redacted_screenshot_b64)?;
    let (orig_w, orig_h) = dyn_img.dimensions();

    // Expand by 0.5 cell width/height on each side so border targets sit cleanly
    // near the center of the Stage-2 crop.
    let cw = (cell.x1 - cell.x0).max(1.0);
    let ch = (cell.y1 - cell.y0).max(1.0);
    let cx0 = (cell.x0 - cw * 0.5).floor().max(0.0) as u32;
    let cy0 = (cell.y0 - ch * 0.5).floor().max(0.0) as u32;
    let cx1 = (cell.x1 + cw * 0.5).ceil().min(orig_w as f64) as u32;
    let cy1 = (cell.y1 + ch * 0.5).ceil().min(orig_h as f64) as u32;
    let crop_w = cx1.saturating_sub(cx0).max(8);
    let crop_h = cy1.saturating_sub(cy0).max(8);

    let cropped = dyn_img.crop_imm(cx0, cy0, crop_w, crop_h);
    let aspect = (crop_h as f64) / (crop_w as f64);
    let zoom_w = STAGE2_TARGET_WIDTH;
    let zoom_h = ((zoom_w as f64) * aspect).round().clamp(240.0, 640.0) as u32;
    let zoomed = cropped
        .resize_exact(zoom_w, zoom_h, FilterType::Lanczos3)
        .to_rgb8();

    let (gridded, cells) = draw_labeled_grid(&zoomed, STAGE2_COLS, STAGE2_ROWS, 2);
    let b64_jpeg = encode_jpeg_b64(&gridded)?;

    let safe_intent = mask_variables_in_text(&step.intent, variables);
    let mut criteria = BTreeMap::new();
    for code in cells.keys() {
        criteria.insert(code.clone(), format!("Fine cell {code}"));
    }
    criteria.insert(
        CTL_NO_MATCH.into(),
        "The target is NOT present in this zoomed crop.".into(),
    );

    let mut questions = BTreeMap::new();
    questions.insert(
        "grid_cell".into(),
        DecisionQuestion::Choice {
            instructions: format!(
                "In this zoomed crop, which yellow-labeled grid cell (A1..F6) contains the exact center of the clickable target for: \"{safe_intent}\"? Pick `{CTL_NO_MATCH}` if absent."
            ),
            criteria,
        },
    );

    let request = DecisionRequest {
        model: model.to_owned(),
        input: vec![DecisionInputBlock::Image {
            data: b64_jpeg,
            mime_type: "image/jpeg".into(),
            resolution: Some(MediaResolution::Low),
        }],
        questions,
    };

    Ok(CompiledVisualGridStage2 {
        request,
        stage1_cell: stage1_cell.to_owned(),
        stage1_confidence,
        crop_x0: cx0 as f64,
        crop_y0: cy0 as f64,
        crop_w: crop_w as f64,
        crop_h: crop_h as f64,
        zoom_w,
        zoom_h,
        cells,
    })
}

/// Resolve Stage 2 probabilities into an exact pixel coordinate `(x, y)` in the
/// **original screenshot pixel space** using adjacent-only Top-2 Soft-Argmax.
pub fn evaluate_visual_grid_stage2(
    response: &DecisionResponse,
    stage2: &CompiledVisualGridStage2,
) -> Stage2Evaluation {
    let Some(DecisionAnswer::Choice {
        choice,
        probabilities,
        confidence,
    }) = response.answers.get("grid_cell")
    else {
        return Stage2Evaluation::InvalidResponse(
            "Missing `grid_cell` choice answer in visual grid Stage 2 response".into(),
        );
    };

    if choice == CTL_NO_MATCH {
        return Stage2Evaluation::NoMatch {
            confidence: *confidence,
        };
    }
    let Some(primary) = stage2.cells.get(choice) else {
        return Stage2Evaluation::InvalidResponse(format!(
            "Visual grid Stage 2 returned unknown cell `{choice}`"
        ));
    };

    // Adjacent-only Top-2 Soft-Argmax: blend the runner-up cell ONLY when it
    // touches the winning cell (|drow| <= 1 && |dcol| <= 1), yielding sub-cell
    // precision without ever averaging distant bimodal peaks into empty space.
    let mut ranked: Vec<(&String, f64)> = probabilities
        .iter()
        .filter(|(k, _)| stage2.cells.contains_key(*k))
        .map(|(k, &p)| (k, p))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    let (mut zx, mut zy) = primary.center();
    if let Some((_, p1)) = ranked.first().copied() {
        if let Some((k2, p2)) = ranked.get(1).copied() {
            if let Some(second) = stage2.cells.get(k2) {
                let adj = primary.row.abs_diff(second.row) <= 1
                    && primary.col.abs_diff(second.col) <= 1;
                if adj && p1 + p2 > 0.0 && p2 >= 0.08 {
                    let (x1, y1) = primary.center();
                    let (x2, y2) = second.center();
                    zx = (x1 * p1 + x2 * p2) / (p1 + p2);
                    zy = (y1 * p1 + y2 * p2) / (p1 + p2);
                }
            }
        }
    }

    let orig_x = stage2.crop_x0 + (zx / (stage2.zoom_w as f64)) * stage2.crop_w;
    let orig_y = stage2.crop_y0 + (zy / (stage2.zoom_h as f64)) * stage2.crop_h;

    Stage2Evaluation::Resolved(VisualGridPoint {
        x: orig_x.round(),
        y: orig_y.round(),
        stage1_cell: stage2.stage1_cell.clone(),
        stage1_confidence: stage2.stage1_confidence,
        stage2_cell: choice.clone(),
        stage2_confidence: *confidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DecisionUsage, IntentOp};

    fn synthetic_retina_png_b64(w: u32, h: u32) -> String {
        let img = RgbImage::from_pixel(w, h, Rgb([28, 32, 40]));
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
    }

    fn dummy_step() -> IntentStep {
        IntentStep {
            id: "s1".into(),
            intent: "Click the orange multiply icon".into(),
            op: IntentOp::Click,
            value: None,
            keys: None,
            same_view_group: None,
            expect_transition: false,
            verify: None,
            verify_settle_ms: None,
        }
    }

    #[test]
    fn retina_two_stage_grid_maps_coordinates_back_to_original_pixels() {
        let orig_w = 2200;
        let orig_h = 1400;
        let b64 = synthetic_retina_png_b64(orig_w, orig_h);
        let step = dummy_step();
        let vars = BTreeMap::new();

        let s1 = compile_visual_grid_stage1("gemini-decision-2", &b64, &step, &vars)
            .expect("stage1 compile");
        assert_eq!(s1.orig_w, orig_w);
        assert_eq!(s1.orig_h, orig_h);
        assert_eq!(s1.cells.len(), STAGE1_COLS * STAGE1_ROWS);
        assert!(s1.request.questions.contains_key("grid_cell"));
        assert!(s1.request.questions.contains_key("safety"));

        // Pick center cell D5 (row=3, col=4) -> center roughly (56.25% * 2200 = 1237.5, 58.33% * 1400 = 816.7)
        let s1_resp = DecisionResponse {
            answers: BTreeMap::from([(
                "grid_cell".into(),
                DecisionAnswer::Choice {
                    choice: "D5".into(),
                    probabilities: BTreeMap::from([("D5".into(), 0.92)]),
                    confidence: 0.92,
                },
            )]),
            usage: DecisionUsage::default(),
        };
        let eval1 = evaluate_visual_grid_stage1(&s1_resp, &s1);
        let (cell_code, conf1) = match eval1 {
            Stage1Evaluation::Selected {
                cell_code,
                confidence,
                ..
            } => (cell_code, confidence),
            other => panic!("expected Selected, got {other:?}"),
        };
        assert_eq!(cell_code, "D5");

        let s2 = compile_visual_grid_stage2(
            "gemini-decision-2",
            &b64,
            &step,
            &vars,
            &s1,
            &cell_code,
            conf1,
        )
        .expect("stage2 compile");
        assert_eq!(s2.cells.len(), STAGE2_COLS * STAGE2_ROWS);
        // With symmetrical 0.5 margin around D5, the exact center of the crop IS the center of D5.
        // Cells C3/C4/D3/D4 straddle the center of the 6x6 grid; blending adjacent C3 & D4 hits dead center!
        let s2_resp = DecisionResponse {
            answers: BTreeMap::from([(
                "grid_cell".into(),
                DecisionAnswer::Choice {
                    choice: "C3".into(),
                    probabilities: BTreeMap::from([("C3".into(), 0.50), ("D4".into(), 0.50)]),
                    confidence: 0.50,
                },
            )]),
            usage: DecisionUsage::default(),
        };
        let pt = match evaluate_visual_grid_stage2(&s2_resp, &s2) {
            Stage2Evaluation::Resolved(pt) => pt,
            other => panic!("expected Resolved, got {other:?}"),
        };
        let (expected_x, expected_y) = s1.cells["D5"].center();
        assert!(
            (pt.x - expected_x).abs() <= 4.0 && (pt.y - expected_y).abs() <= 4.0,
            "expected near ({expected_x:.1}, {expected_y:.1}), got ({}, {})",
            pt.x,
            pt.y
        );
    }

    #[test]
    fn non_adjacent_bimodal_probabilities_do_not_average_into_empty_middle() {
        let b64 = synthetic_retina_png_b64(1000, 700);
        let step = dummy_step();
        let vars = BTreeMap::new();
        let s1 = compile_visual_grid_stage1("gemini-decision-2", &b64, &step, &vars).unwrap();
        let s2 = compile_visual_grid_stage2("gemini-decision-2", &b64, &step, &vars, &s1, "A1", 0.9)
            .unwrap();

        // A1 (top-left) = 0.55, F6 (bottom-right, far away!) = 0.45 -> must stay at A1 center, NOT average!
        let s2_resp = DecisionResponse {
            answers: BTreeMap::from([(
                "grid_cell".into(),
                DecisionAnswer::Choice {
                    choice: "A1".into(),
                    probabilities: BTreeMap::from([("A1".into(), 0.55), ("F6".into(), 0.45)]),
                    confidence: 0.55,
                },
            )]),
            usage: DecisionUsage::default(),
        };
        let pt = match evaluate_visual_grid_stage2(&s2_resp, &s2) {
            Stage2Evaluation::Resolved(pt) => pt,
            other => panic!("expected Resolved, got {other:?}"),
        };
        let a1_cx = s2.crop_x0 + (s2.cells["A1"].center().0 / (s2.zoom_w as f64)) * s2.crop_w;
        let a1_cy = s2.crop_y0 + (s2.cells["A1"].center().1 / (s2.zoom_h as f64)) * s2.crop_h;
        assert!((pt.x - a1_cx.round()).abs() <= 1.0);
        assert!((pt.y - a1_cy.round()).abs() <= 1.0);
    }
}
