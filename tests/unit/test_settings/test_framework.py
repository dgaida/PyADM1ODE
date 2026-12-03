"""The settings framework: patch, versions, guards and the service."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import Field

from pyadm1.settings import (
    Guards,
    GuardValue,
    InMemorySettingsStore,
    JsonlSettingsStore,
    SettingsBound,
    SettingsConflictError,
    SettingsModel,
    SettingsService,
    SettingsValidationError,
    SettingsVersion,
    merge_patch,
    parameter_model,
    settings_diff,
)


class Inner(SettingsModel):
    gain: float = Field(1.0, gt=0, description="Loop gain [-].")
    limit: float | None = Field(None, description="Upper limit; null for none.")


class Demo(SettingsModel):
    name: str = Field("a", description="Which inner block is active.")
    blocks: dict[str, Inner] = Field(default_factory=lambda: {"a": Inner(), "b": Inner(gain=2.0)})

    @classmethod
    def prepare_patch(cls, document, patch):
        # Switching the active block resets its gain, like a cost function reset.
        if "name" in patch and patch["name"] != document["name"] and "blocks" not in patch:
            document["blocks"][patch["name"]] = {"gain": 1.0}
        return document

    def guard_view(self):
        # Rules on "active.*" apply to the active block only.
        view = super().guard_view()
        block = self.blocks[self.name]
        view.append(GuardValue("active.gain", f"blocks.{self.name}.gain", block.gain))
        view.append(GuardValue("active.limit", f"blocks.{self.name}.limit", block.limit, unbounded=float("inf")))
        return view


# ----------------------------------------------------------------------
# Patch and diff
# ----------------------------------------------------------------------
class TestPatch:
    def test_merge_patch_follows_rfc_7396(self):
        assert merge_patch({"a": {"b": 1, "c": 2}, "d": 3}, {"a": {"b": 5, "c": None}, "e": [1]}) == {
            "a": {"b": 5},
            "d": 3,
            "e": [1],
        }

    def test_diff_lists_leaves(self):
        changes = settings_diff({"a": {"b": 1}, "x": 1}, {"a": {"b": 2, "c": 3}})
        assert [(c.path, c.old, c.new) for c in changes] == [("a.b", 1, 2), ("a.c", None, 3), ("x", 1, None)]


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
class TestModel:
    def test_unknown_field_is_rejected_under_its_path(self):
        with pytest.raises(SettingsValidationError) as info:
            Demo.from_document({"blocks": {"a": {"gian": 2.0}}})
        assert info.value.errors == ["blocks.a.gian: Extra inputs are not permitted"]

    def test_document_round_trip(self):
        demo = Demo(name="b")
        assert Demo.from_document(demo.to_document()) == demo

    def test_describe_is_a_json_schema_with_descriptions(self):
        schema = Demo.describe()
        assert schema["properties"]["name"]["description"] == "Which inner block is active."
        assert "Inner" in schema["$defs"]

    def test_parameter_model_reads_signature_and_docstring(self):
        def factory(plant, w_limit: float = 1000.0, shape: str = "quadratic", *, seed: int | None = None):
            """A cost.

            Args:
                plant: Run object.
                w_limit: Weight of a limit violation
                    [EUR per unit].
                shape: Penalty shape.
                seed: Random seed.
            """

        model = parameter_model(factory, "factory_parameters", exclude=("plant",))
        assert set(model.model_fields) == {"w_limit", "shape", "seed"}
        assert model.model_fields["w_limit"].description == "Weight of a limit violation [EUR per unit]."
        assert model(w_limit=5.0).shape == "quadratic"
        assert model.__doc__ == "A cost."
        with pytest.raises(ValueError):
            model(w_limt=5.0)


# ----------------------------------------------------------------------
# Guards
# ----------------------------------------------------------------------
class TestGuards:
    def test_nested_file_layout_is_flattened(self):
        guards = Guards.from_mapping({"blocks": {"*": {"gain": {"le": 5.0, "reason": "r"}}}, "active": {"limit": {"le": 9.0}}})
        assert set(guards.rules) == {"blocks.*.gain", "active.limit"}
        assert guards.to_list()[0]["path"] == "blocks.*.gain"

    def test_rule_without_bound_is_rejected(self):
        with pytest.raises(ValueError):
            Guards.from_mapping({"blocks": {"a": {"gain": {"status": "agreed"}}}})

    def test_wildcard_checks_every_block(self):
        guards = Guards.from_mapping({"blocks": {"*": {"gain": {"le": 1.5}}}})
        found = guards.check(Demo())
        assert [v.path for v in found] == ["blocks.b.gain"]
        assert "must be <= 1.5" in str(found[0])

    def test_view_paths_and_unbounded_values(self):
        guards = Guards.from_mapping({"active": {"limit": {"le": 9.0}}})
        assert [v.path for v in guards.check(Demo())] == ["blocks.a.limit"]  # missing limit counts as inf
        assert guards.check(Demo(blocks={"a": Inner(limit=3.0), "b": Inner()})) == []

    def test_fixed_rule(self):
        guards = Guards.from_mapping({"name": {"fixed": "a"}})
        assert guards.check(Demo()) == []
        assert guards.check(Demo(name="b"))[0].message == "must be 'a', got 'b'"

    def test_rule_on_missing_value_is_skipped_by_default(self):
        guards = Guards.from_mapping({"blocks": {"zzz": {"gain": {"le": 1.0}}}})
        assert guards.check(Demo()) == []

    def test_load_from_yaml(self, tmp_path: Path):
        file = tmp_path / "g.yaml"
        file.write_text("blocks:\n  a:\n    gain: {ge: 0.5, status: agreed, reason: 'floor'}\n")
        guards = Guards.load(file)
        assert guards.rules["blocks.a.gain"].status == "agreed"


# ----------------------------------------------------------------------
# Service and stores
# ----------------------------------------------------------------------
@pytest.fixture
def service() -> SettingsService[Demo]:
    return SettingsService(InMemorySettingsStore(Demo))


class TestService:
    def test_stores_the_initial_version(self, service):
        current = service.current()
        assert (current.version, current.kind, current.parent) == (1, "initial", None)
        assert service.settings == Demo()

    def test_apply_stores_a_new_version_with_author_and_reason(self, service):
        version = service.apply({"blocks": {"a": {"gain": 3.0}}}, author="tyn", reason="more gain")
        assert (version.version, version.parent, version.author, version.reason) == (2, 1, "tyn", "more gain")
        assert service.settings.blocks["a"].gain == 3.0
        assert [str(c) for c in service.diff(1)] == ["blocks.a.gain: 1.0 -> 3.0"]

    def test_change_without_effect_stores_nothing(self, service):
        assert service.apply({"blocks": {"a": {"gain": 1.0}}}, author="t", reason="r").version == 1

    def test_invalid_change_stores_nothing(self, service):
        with pytest.raises(SettingsValidationError) as info:
            service.apply({"blocks": {"a": {"gain": -1.0}}}, author="t", reason="r")
        assert info.value.errors == ["blocks.a.gain: Input should be greater than 0"]
        assert service.current().version == 1

    def test_author_and_reason_are_required(self, service):
        with pytest.raises(ValueError):
            service.apply({"blocks": {"a": {"gain": 3.0}}}, author="", reason="r")

    def test_prepare_patch_hook(self, service):
        service.apply({"blocks": {"b": {"gain": 4.0}}}, author="t", reason="r")
        service.apply({"name": "b"}, author="t", reason="switch")
        assert service.settings.blocks["b"].gain == 1.0

    def test_null_removes_a_field(self, service):
        service.apply({"blocks": {"a": {"limit": 2.0}}}, author="t", reason="r")
        service.apply({"blocks": {"a": {"limit": None}}}, author="t", reason="r")
        assert service.settings.blocks["a"].limit is None

    def test_changes_and_validate_do_not_store(self, service):
        assert [c.path for c in service.changes({"name": "b"})] == ["blocks.b.gain", "name"]
        assert service.validate({"name": "b"}).name == "b"
        assert service.current().version == 1

    def test_replace_stores_complete_settings(self, service):
        version = service.replace(Demo(name="b"), author="t", reason="read from plant")
        assert version.version == 2 and service.settings.name == "b"

    def test_rollback_restores_an_old_version_as_a_new_one(self, service):
        service.apply({"name": "b"}, author="t", reason="r")
        version = service.rollback(1, author="t", reason="back")
        assert (version.version, version.kind, version.source_version) == (3, "rollback", 1)
        assert service.settings.name == "a"
        with pytest.raises(KeyError):
            service.get(9)

    def test_expected_version_prevents_lost_updates(self, service):
        service.apply({"name": "b"}, author="t", reason="r")
        with pytest.raises(SettingsConflictError):
            service.apply({"name": "a"}, author="t", reason="r", expected_version=1)
        service.apply({"name": "a"}, author="t", reason="r", expected_version=2)

    def test_guards_reject_changes_and_initial_settings(self):
        guards = Guards.from_mapping({"active": {"gain": {"le": 2.0, "reason": "cap"}}})
        service = SettingsService(InMemorySettingsStore(Demo), guards=guards)
        with pytest.raises(SettingsValidationError) as info:
            service.apply({"blocks": {"a": {"gain": 3.0}}}, author="t", reason="r")
        assert info.value.guard_violations[0].path == "blocks.a.gain"
        service.apply({"blocks": {"b": {"gain": 3.0}}}, author="t", reason="inactive block")  # not guarded
        with pytest.raises(SettingsValidationError):
            service.apply({"name": "b", "blocks": {"b": {"gain": 3.0}}}, author="t", reason="would activate it")
        with pytest.raises(SettingsValidationError):
            SettingsService(
                InMemorySettingsStore(Demo), initial=Demo(blocks={"a": Inner(gain=5.0), "b": Inner()}), guards=guards
            )

    def test_describe(self, service):
        assert "blocks" in service.describe()["properties"]


class TestStores:
    def test_store_rejects_a_version_that_does_not_follow(self):
        store = InMemorySettingsStore(Demo)
        store.append(SettingsVersion[Demo](version=1, author="a", reason="b", settings=Demo()))
        with pytest.raises(SettingsConflictError):
            store.append(SettingsVersion[Demo](version=3, parent=1, author="a", reason="b", settings=Demo()))
        with pytest.raises(SettingsConflictError):
            store.append(SettingsVersion[Demo](version=2, parent=None, author="a", reason="b", settings=Demo()))

    def test_jsonl_store_keeps_every_version_across_instances(self, tmp_path: Path):
        path = tmp_path / "s" / "history.jsonl"
        first = SettingsService(JsonlSettingsStore(path, Demo))
        first.apply({"name": "b"}, author="t", reason="r")
        second = SettingsService(JsonlSettingsStore(path, Demo))
        assert [v.version for v in second.history()] == [1, 2]
        assert second.settings.name == "b"
        assert second.current().created_at.tzinfo is not None

    def test_jsonl_store_names_a_broken_line(self, tmp_path: Path):
        path = tmp_path / "history.jsonl"
        path.write_text('{"version": 1, "author": "a", "reason": "b", "settings": {}}\n{"broken": true}\n')
        with pytest.raises(ValueError, match="line 2"):
            JsonlSettingsStore(path, Demo).versions()

    def test_jsonl_store_waits_for_a_lock_and_removes_a_stale_one(self, tmp_path: Path):
        path = tmp_path / "history.jsonl"
        store = JsonlSettingsStore(path, Demo, lock_timeout=0.2, stale_lock=0.0)
        store.lock_path.write_text("123")  # stale at once
        store.append(SettingsVersion[Demo](version=1, author="a", reason="b", settings=Demo()))
        assert not store.lock_path.exists()
        busy = JsonlSettingsStore(path, Demo, lock_timeout=0.2, stale_lock=60.0)
        busy.lock_path.write_text("123")
        with pytest.raises(TimeoutError):
            busy.append(SettingsVersion[Demo](version=2, parent=1, author="a", reason="b", settings=Demo()))
        busy.lock_path.unlink()


class TestBound:
    def test_sync_applies_only_new_versions(self, service):
        applied = []

        class Target:
            def run(self):
                return "ran"

        bound = SettingsBound(Target(), service, lambda target, settings, runtime: applied.append(settings.name))
        assert bound.sync() == 1 and bound.sync() == 1
        service.apply({"name": "b"}, author="t", reason="r")
        assert bound.sync() == 2
        assert applied == ["a", "b"]
        assert bound.run() == "ran"  # passed through to the target
