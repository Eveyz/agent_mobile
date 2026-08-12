#[test]
fn runtime_source_has_no_platform_or_provider_access() {
    let source = [
        include_str!("../src/lib.rs"),
        include_str!("../src/runtime.rs"),
    ]
    .join("\n");
    let forbidden = [
        concat!("req", "west"),
        concat!("std", "::fs"),
        concat!("std", "::process"),
        concat!("tokio", "::process"),
        concat!("std", "::env"),
        concat!("current", "_dir"),
        concat!("home", "_dir"),
        concat!("rusq", "lite"),
        concat!("dir", "s::"),
        concat!("supa", "base"),
        concat!("tau", "ri"),
        concat!("flut", "ter"),
    ];
    for needle in forbidden {
        assert!(!source.contains(needle), "runtime contains {needle}");
    }
}
