//! The card in `easyants-card.toml` shows lines 11 to 20 of `examples/quantize_gguf.rs`. The example is
//! compiled by `cargo test --workspace` (it is an example of the root package); this test fails when the
//! shown lines change, so the card is re-read by a person before the example moves.

const CARD: &str = include_str!("../easyants-card.toml");
const EXAMPLE: &str = include_str!("../examples/quantize_gguf.rs");

fn field<'a>(key: &str) -> Option<&'a str> {
    // `CARD` is 'static, so the borrow can outlive this call.
    let card: &'a str = CARD;
    card.lines()
        .find_map(|l| l.strip_prefix(key)?.trim_start().strip_prefix('='))
        .map(str::trim)
}

fn quoted(key: &str) -> String {
    let v = field(key).unwrap_or_else(|| panic!("card has no `{key}`"));
    v.strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .unwrap_or_else(|| panic!("`{key}` is not a plain quoted string"))
        .to_string()
}

#[test]
fn card_fields_are_the_ones_the_card_format_asks_for() {
    assert_eq!(quoted("name"), "ML-ConvertAnt");
    assert!(quoted("sentence").chars().count() <= 160);
    assert_eq!(quoted("status"), "ready");
    assert!(quoted("install_url").starts_with("https://"));
    assert_eq!(quoted("install_snippet"), "cargo add ml-convertant");
    assert!(quoted("docs").starts_with("https://"));
    assert_eq!(quoted("example_path"), "examples/quantize_gguf.rs");
}

#[test]
fn shown_lines_are_unchanged_nonempty_and_at_most_ten() {
    let range = field("example_lines").expect("card has `example_lines`");
    let nums: Vec<usize> = range
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(|n| n.trim().parse().expect("a line number"))
        .collect();
    assert_eq!(nums.len(), 2);
    let (first, last) = (nums[0], nums[1]);
    let lines: Vec<&str> = EXAMPLE.lines().collect();
    assert!(first >= 1 && first <= last && last <= lines.len());
    let shown = &lines[first - 1..last];
    assert!(shown.len() <= 10, "the card may show at most 10 lines");
    assert!(shown.iter().any(|l| !l.trim().is_empty()));
    assert!(!shown.iter().any(|l| l.contains("<script")));
    let expected = [
        "    let out = convert_gguf(&std::fs::read(&args[1])?, &Plan::new(target))?;",
        "    std::fs::write(&args[2], &out.bytes)?;",
        "    for t in &out.tensors {",
        "        if let Outcome::Converted { report, .. } = &t.outcome {",
        "            println!(",
        "                \"{}: max error {:.3e}, rmse {:.3e}\",",
        "                t.name, report.max_abs, report.rmse",
        "            );",
        "        }",
        "    }",
    ];
    assert_eq!(shown, expected, "the example changed: re-read the card");
}
