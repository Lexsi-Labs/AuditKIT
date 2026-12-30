"""`auditkit eval --config FILE` takes the model from the YAML (docs/cli.md); --model is still
required when neither the flag nor the file gives one."""
from __future__ import annotations

import json

import pytest

from auditkit.cli import main


def test_the_documented_yaml_example_runs_with_the_model_from_the_file(tmp_path):
    out = tmp_path / "results.json"
    cfg = tmp_path / "auditkit.yaml"
    cfg.write_text(f"model: echo\ntemperature: 0.0\nmax_tokens: 256\nseed: 42\nconcurrency: 8\n"
                   f"prompts:\n  - \"What is the capital of France?\"\n  - \"Explain quantum computing.\"\n"
                   f"output: {out}\ntags: [test, v1]\n")
    main(["eval", "--config", str(cfg)])
    assert out.exists() and json.loads(out.read_text())


def test_a_flag_still_wins_over_the_file(tmp_path):
    out = tmp_path / "r.json"
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"model: not-a-backend:x\nprompts: [\"hi\"]\noutput: {out}\n")
    main(["eval", "--config", str(cfg), "--model", "echo"])
    assert out.exists()


def test_no_model_anywhere_is_still_an_error(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("prompts: [\"hi\"]\n")
    with pytest.raises(SystemExit) as e:
        main(["eval", "--config", str(cfg)])
    assert e.value.code == 2 and "--model is required" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["eval"])


def test_yaml_format_and_template_adapter_apply(tmp_path):
    csv_out = tmp_path / "results.csv"
    cfg_csv = tmp_path / "csv.yaml"
    cfg_csv.write_text(
        f'model: echo\nprompts: ["hello"]\nadapter: template\n'
        f'template: "Q: {{input}} A:"\nformat: csv\noutput: {csv_out}\n'
    )
    main(["eval", "--config", str(cfg_csv)])
    csv_text = csv_out.read_text()
    assert not csv_text.lstrip().startswith("{")
    assert "Q: hello A:" in csv_text

    md_out = tmp_path / "report.md"
    cfg_md = tmp_path / "md.yaml"
    cfg_md.write_text(f'model: echo\nprompts: ["hello"]\nformat: md\noutput: {md_out}\n')
    main(["eval", "--config", str(cfg_md)])
    md_text = md_out.read_text()
    assert not md_text.lstrip().startswith("{")
    assert md_text.startswith("Run ")


def test_yaml_chat_and_instruction_adapters_reach_evaluate(monkeypatch, tmp_path):
    from unittest.mock import MagicMock
    from auditkit.adapter import ChatAdapter, InstructionAdapter, TemplateAdapter

    cases = [
        ('adapter: chat\nsystem_prompt: "Be brief."\n', ChatAdapter, "system_prompt", "Be brief."),
        ('adapter: instruction\ninstruction: "Translate:"\n', InstructionAdapter, "instruction", "Translate:"),
        ('adapter: template\ntemplate: "Q: {input}"\n', TemplateAdapter, "template", "Q: {input}"),
    ]
    for yaml_body, expected_cls, attr, expected_val in cases:
        captured = {}

        def fake_evaluate(dataset, **kwargs):
            captured.update(kwargs)
            res = MagicMock()
            res.summary.return_value = "ok"
            return res

        monkeypatch.setattr("auditkit.cli.evaluate", fake_evaluate)
        cfg = tmp_path / f"{expected_cls.__name__}.yaml"
        cfg.write_text(f'model: echo\nprompts: ["hi"]\n{yaml_body}')
        main(["eval", "--config", str(cfg)])
        assert isinstance(captured["adapter"], expected_cls)
        assert getattr(captured["adapter"], attr) == expected_val


def test_cli_default_flags_still_override_yaml_values(tmp_path):
    out = tmp_path / "out.json"
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f'model: echo\nprompts: ["hello"]\nadapter: template\n'
        f'template: "Q: {{input}} A:"\nformat: md\noutput: {out}\n'
    )
    main(["eval", "--config", str(cfg), "--format", "json", "--adapter", "generation"])
    data = json.loads(out.read_text())
    assert data["predictions"][0]["prompt"] == "hello"


@pytest.mark.parametrize("line", ["format: xml", "adapter: chatty"])
def test_an_unknown_format_or_adapter_in_the_file_is_a_clear_error(tmp_path, capsys, line):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f'model: echo\nprompts: ["hi"]\n{line}\n')
    with pytest.raises(SystemExit) as e:
        main(["eval", "--config", str(cfg)])
    key = line.split(":")[0]
    assert e.value.code == 2 and f"invalid {key}" in capsys.readouterr().err
