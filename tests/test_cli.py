"""Phase 0 exit gate: `capseq --help` lists every subcommand; version works."""

from typer.testing import CliRunner

from capseq.cli import app

runner = CliRunner()

EXPECTED_COMMANDS = [
    "synth", "download", "label", "split",
    "baseline", "probe", "finetune", "report", "run-all",
]


def test_help_lists_all_subcommands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in EXPECTED_COMMANDS:
        assert cmd in result.output, f"missing subcommand in --help: {cmd}"


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip()


def test_each_subcommand_has_help():
    for cmd in EXPECTED_COMMANDS:
        result = runner.invoke(app, [cmd, "--help"])
        assert result.exit_code == 0, f"{cmd} --help failed"
