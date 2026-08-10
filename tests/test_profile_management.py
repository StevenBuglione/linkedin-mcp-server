from unittest.mock import AsyncMock, MagicMock

import pytest
from patchright.async_api import Error as PlaywrightError
from pydantic import ValidationError

from linkedin_mcp_server.profile_management import (
    LinkedInProfileManager,
    OpenToWorkUpdate,
    ProfileUpdate,
    ProjectUpdate,
)


def test_profile_update_rejects_unknown_fields():
    with pytest.raises(ValidationError, match="unexpected"):
        ProfileUpdate.model_validate({"headline": "Engineer", "unexpected": True})


def test_profile_update_rejects_duplicate_skills_case_insensitively():
    with pytest.raises(ValidationError, match="unique"):
        ProfileUpdate.model_validate({"skills": ["Go", "go"]})


def test_project_description_includes_links():
    project = ProjectUpdate.model_validate(
        {
            "name": "Spice",
            "description": "A Go application framework.",
            "url": "https://github.com/spice-framework/spice",
            "documentation_url": "https://spiceframework.dev/framework/",
        }
    )

    assert project.rendered_description() == (
        "A Go application framework.\n\n"
        "Project: https://github.com/spice-framework/spice\n"
        "Documentation: https://spiceframework.dev/framework/"
    )


def test_open_to_work_rejects_more_than_five_titles():
    with pytest.raises(ValidationError, match="at most 5"):
        OpenToWorkUpdate.model_validate(
            {
                "target_titles": [f"Title {index}" for index in range(6)],
                "workplace_types": ["Remote"],
                "remote_locations": ["United States"],
            }
        )


def test_open_to_work_rejects_noncanonical_workplace_type():
    with pytest.raises(ValidationError, match="On-site"):
        OpenToWorkUpdate.model_validate(
            {
                "target_titles": ["Software Engineer"],
                "workplace_types": ["Anywhere"],
            }
        )


@pytest.mark.asyncio
async def test_navigate_retries_transient_linkedin_abort():
    page = MagicMock()
    page.goto = AsyncMock(
        side_effect=[PlaywrightError("Page.goto: net::ERR_ABORTED"), None]
    )
    page.wait_for_timeout = AsyncMock()
    manager = LinkedInProfileManager(page)

    await manager._navigate("https://www.linkedin.com/in/example/")

    assert page.goto.await_count == 2


@pytest.mark.asyncio
async def test_apply_is_idempotent_and_reports_partial_failures(monkeypatch):
    manager = LinkedInProfileManager(MagicMock())
    monkeypatch.setattr(manager, "_resolve_profile_url", AsyncMock())
    monkeypatch.setattr(manager, "_update_headline", AsyncMock(return_value=False))
    monkeypatch.setattr(
        manager, "_update_about", AsyncMock(side_effect=RuntimeError("form changed"))
    )

    result = await manager.apply(
        ProfileUpdate(headline="Software Engineer", about="About text")
    )

    assert result["status"] == "partial"
    assert result["operations"] == [
        {"section": "headline", "key": "headline", "status": "unchanged"},
        {
            "section": "about",
            "key": "about",
            "status": "error",
            "message": "RuntimeError: form changed",
        },
    ]
    assert result["errors"] == [result["operations"][1]]


@pytest.mark.asyncio
async def test_apply_reconciles_open_to_work(monkeypatch):
    manager = LinkedInProfileManager(MagicMock())
    monkeypatch.setattr(manager, "_resolve_profile_url", AsyncMock())
    update_open_to_work = AsyncMock(return_value=True)
    monkeypatch.setattr(manager, "_update_open_to_work", update_open_to_work)
    preferences = OpenToWorkUpdate(
        target_titles=["Senior Software Engineer"],
        workplace_types=["Remote"],
        remote_locations=["United States"],
    )

    result = await manager.apply(ProfileUpdate(open_to_work=preferences))

    update_open_to_work.assert_awaited_once_with(preferences)
    assert result["status"] == "success"
    assert result["operations"] == [
        {
            "section": "open_to_work",
            "key": "job_preferences",
            "status": "updated",
        }
    ]


@pytest.mark.asyncio
async def test_ensure_skill_uses_case_insensitive_loaded_skill_cache():
    manager = LinkedInProfileManager(MagicMock())
    manager._known_skills = {"powershell", "terraform"}

    assert await manager._ensure_skill("PowerShell") is False
    assert await manager._ensure_skill("Terraform") is False
