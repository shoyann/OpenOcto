"""CLI dispatch contracts; mocked runners are not experiment evidence."""
import json

from openocto import cli


def test_cli_lists_public_registered_scenarios(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["openocto", "scenarios"])
    assert cli.main() == 0
    records = json.loads(capsys.readouterr().out)
    assert {row["id"] for row in records} >= {"lab001", "lab002"}
    assert all("world_factory" not in row for row in records)


def test_engineering_dispatch_resolves_scenario_seed_budget_and_instruction(monkeypatch, capsys):
    import openocto.evaluation.runner as runner
    captured = []
    def execute(settings, **kwargs):
        captured.append(settings)
        return {"status": "success", "fixture": True}
    monkeypatch.setattr(runner, "run_episode", execute)
    monkeypatch.setattr(cli.signal, "signal", lambda *args: None)
    monkeypatch.setattr("sys.argv", ["openocto", "engineering", "--scenario", "lab002"])
    assert cli.main() == 0
    assert captured[0].scenario_id == "lab002"
    assert captured[0].seed == 2000
    assert captured[0].control_step_budget == 12000
    assert "block" in captured[0].instruction.lower()
    assert json.loads(capsys.readouterr().out)["fixture"] is True


def test_parser_leaves_scenario_defaults_for_configuration_resolution():
    args = cli._parser().parse_args(["run", "--scenario", "lab002"])
    assert args.scenario_id == "lab002"
    assert args.seed is None
    assert args.instruction is None


def test_native_replay_listener_stays_on_loopback(monkeypatch, tmp_path):
    recording = tmp_path / "recording.rrd"
    recording.write_bytes(b"CLI dispatch fixture, not replay evidence")
    calls = []
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/bin/rerun")
    monkeypatch.setattr(cli.subprocess, "call", lambda command: calls.append(command) or 0)
    monkeypatch.setattr("sys.argv", ["openocto", "replay", str(recording)])
    assert cli.main() == 0
    assert calls == [["/bin/rerun", "--bind", "127.0.0.1", str(recording.resolve())]]
