# Phase 1A-Review 自动化复核

使用项目本地 Python 运行。权限异常与坏图测试中的 failed 行是预期的合成故障。

## pip check

退出码 `0`。

```text
No broken requirements found.
```

## unittest discover -s tests -v

退出码 `0`。

```text
test_alpha_is_preserved_outside_and_inside_mask (test_phase1a.Phase1ATests.test_alpha_is_preserved_outside_and_inside_mask) ... ok
test_foreground_mask_is_smaller_than_polygon_mask (test_phase1a.Phase1ATests.test_foreground_mask_is_smaller_than_polygon_mask) ... ok
test_input_safety_limit (test_phase1a.Phase1ATests.test_input_safety_limit) ... ok
test_mask_is_bounded_and_binary (test_phase1a.Phase1ATests.test_mask_is_bounded_and_binary) ... ok
test_pixel_protection_changes_only_mask (test_phase1a.Phase1ATests.test_pixel_protection_changes_only_mask) ... ok
test_webp_png_jpg_and_unicode_paths_decode (test_phase1a.Phase1ATests.test_webp_png_jpg_and_unicode_paths_decode) ... ok
test_cli_source_protection_including_overwrite_and_reports (test_phase1a1.PathSafetyTests.test_cli_source_protection_including_overwrite_and_reports) ... ok
test_exclusive_and_explicit_artifact_writes (test_phase1a1.PathSafetyTests.test_exclusive_and_explicit_artifact_writes) ... ok
test_windows_junction_and_hardlink_are_rejected (test_phase1a1.PathSafetyTests.test_windows_junction_and_hardlink_are_rejected) ... ok
test_clips_polygon_and_dilation_to_protected_pixels (test_phase1a1.RegressionTests.test_clips_polygon_and_dilation_to_protected_pixels) ... ok
test_l_alpha_and_palette_transparency_survive_png_roundtrip (test_phase1a1.RegressionTests.test_l_alpha_and_palette_transparency_survive_png_roundtrip) ... ok
test_records_fallback_and_conservative_mode_skips_unreliable_box (test_phase1a1.RegressionTests.test_records_fallback_and_conservative_mode_skips_unreliable_box) ... ok
test_same_stem_in_one_group_is_rejected_even_with_overwrite (test_phase1a1.RegressionTests.test_same_stem_in_one_group_is_rejected_even_with_overwrite) ... ok
test_single_failure_and_cross_group_filename_isolation (test_phase1a1.RegressionTests.test_single_failure_and_cross_group_filename_isolation) ... [init] 3 input(s); OCR=RapidOCR ONNX Runtime; engine=opencv
[01/03] bad_hash.png
Synthetic fault
  status=failed; detections=0/0; mask=0.000%; total=0.000s
[02/03] bad_image.png
Synthetic fault
  status=failed; detections=0/0; mask=0.000%; total=0.004s
[03/03] cover.png
  status=needs_review; detections=0/0; mask=0.000%; total=0.054s
[done] results=.\tmp56fdplhx\report\A\results.csv; batch=0.058s; statuses={'failed': 2, 'needs_review': 1}
[init] 1 input(s); OCR=RapidOCR ONNX Runtime; engine=opencv
[01/01] cover.png
  status=needs_review; detections=0/0; mask=0.000%; total=0.038s
ok
test_smooth_gradient_gate_rejects_texture (test_phase1a1.RegressionTests.test_smooth_gradient_gate_rejects_texture) ... ok
test_case_insensitive_conflicts_get_stable_unique_names (test_phase1a3.EnglishNamingTests.test_case_insensitive_conflicts_get_stable_unique_names) ... ok
test_inner_digit_ambiguity_blocks_naming_but_not_repair (test_phase1a3.EnglishNamingTests.test_inner_digit_ambiguity_blocks_naming_but_not_repair) ... ok
test_manufacturer_artwork_and_feature_have_distinct_permissions (test_phase1a3.EnglishNamingTests.test_manufacturer_artwork_and_feature_have_distinct_permissions) ... ok
test_multiline_title_order_and_normalization (test_phase1a3.EnglishNamingTests.test_multiline_title_order_and_normalization) ... ok
test_uncertain_or_absent_ocr_returns_temporary_review_name (test_phase1a3.EnglishNamingTests.test_uncertain_or_absent_ocr_returns_temporary_review_name) ... ok
test_windows_name_constraint_falls_back (test_phase1a3.EnglishNamingTests.test_windows_name_constraint_falls_back) ... ok
test_both_source_roots_are_protected_without_aliases (test_phase1a3.EnglishOutputTests.test_both_source_roots_are_protected_without_aliases) ... ok
test_lossless_webp_rgba_keeps_hidden_rgb_and_alpha (test_phase1a3.EnglishOutputTests.test_lossless_webp_rgba_keeps_hidden_rgb_and_alpha) ... ok
test_roundtrip_rejects_protected_or_outside_pixel_change_before_write (test_phase1a3.EnglishOutputTests.test_roundtrip_rejects_protected_or_outside_pixel_change_before_write) ... ok

----------------------------------------------------------------------
Ran 24 tests in 0.805s

OK
[done] results=.\tmp56fdplhx\report\B\results.csv; batch=0.038s; statuses={'needs_review': 1}
```
