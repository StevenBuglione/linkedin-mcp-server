"""Browser-backed management of the authenticated member's profile.

LinkedIn does not expose a supported public API for member-profile editing.
This module therefore drives the same edit forms a signed-in member uses.  It
is intentionally isolated from the read-only scraping engine so callers can
see exactly which operations mutate remote state.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import re
from typing import Any, Literal
from urllib.parse import urlparse

from patchright.async_api import (
    Error as PlaywrightError,
    Locator,
    Page,
    TimeoutError as PlaywrightTimeoutError,
)
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


_PROFILE_URL = "https://www.linkedin.com/in/me/"
_FORM_TIMEOUT_MS = 15_000


class ExperienceDescriptionUpdate(BaseModel):
    """A description-only update for an existing experience record."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^\d+$")
    description: str = Field(max_length=2_000)


class ProjectUpdate(BaseModel):
    """A project to create or reconcile by its exact name."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=255)
    description: str = Field(default="", max_length=2_000)
    url: HttpUrl | None = None
    documentation_url: HttpUrl | None = None

    def rendered_description(self) -> str:
        lines = [self.description.rstrip()]
        if self.url is not None:
            lines.extend(("", f"Project: {self.url}"))
        if self.documentation_url is not None:
            lines.append(f"Documentation: {self.documentation_url}")
        rendered = "\n".join(lines).strip()
        if len(rendered) > 2_000:
            raise ValueError(
                f"project {self.name!r} exceeds LinkedIn's 2,000-character "
                "description limit after its links are included"
            )
        return rendered


class OpenToWorkUpdate(BaseModel):
    """Managed job-preference fields for an existing Open to Work entry."""

    model_config = ConfigDict(extra="forbid")

    enabled: Literal[True] = True
    target_titles: list[str] = Field(min_length=1, max_length=5)
    workplace_types: list[Literal["On-site", "Hybrid", "Remote"]] = Field(min_length=1)
    on_site_locations: list[str] = Field(default_factory=list, max_length=5)
    remote_locations: list[str] = Field(default_factory=list, max_length=5)

    @field_validator(
        "target_titles", "workplace_types", "on_site_locations", "remote_locations"
    )
    @classmethod
    def validate_unique_values(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]
        if any(not value for value in cleaned):
            raise ValueError("Open to Work values must not be empty")
        if len({value.casefold() for value in cleaned}) != len(cleaned):
            raise ValueError("Open to Work values must be unique")
        return cleaned


class ProfileUpdate(BaseModel):
    """Versioned, explicitly managed subset of a member profile."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=1, ge=1, le=1)
    headline: str | None = Field(default=None, min_length=1, max_length=220)
    about: str | None = Field(default=None, max_length=2_600)
    experience_descriptions: list[ExperienceDescriptionUpdate] = Field(
        default_factory=list
    )
    projects: list[ProjectUpdate] = Field(default_factory=list)
    remove_project_ids: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    open_to_work: OpenToWorkUpdate | None = None
    notify_network: bool = False

    @field_validator("remove_project_ids")
    @classmethod
    def validate_project_ids(cls, values: list[str]) -> list[str]:
        if any(not re.fullmatch(r"\d+", value) for value in values):
            raise ValueError("project ids must contain digits only")
        return values

    @field_validator("skills")
    @classmethod
    def validate_skills(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]
        if any(not value for value in cleaned):
            raise ValueError("skill names must not be empty")
        if len({value.casefold() for value in cleaned}) != len(cleaned):
            raise ValueError("skill names must be unique")
        return cleaned


@dataclass(frozen=True)
class OperationResult:
    section: str
    key: str
    status: str
    message: str = ""

    def as_dict(self) -> dict[str, str]:
        result = {"section": self.section, "key": self.key, "status": self.status}
        if self.message:
            result["message"] = self.message
        return result


class LinkedInProfileManager:
    """Apply a validated profile update through LinkedIn's edit forms.

    The browser context is always launched with ``en-US`` by this project.
    Button text is used only for form actions that expose no stable attribute;
    those selectors are deliberately kept here as the explicit locale table.
    Field identity otherwise relies on routes, element roles, placeholders, and
    ARIA attributes observed on the edit forms.
    """

    _ACTION_TEXT = {
        "save": re.compile(r"^\s*Save\s*$"),
        "delete_project": re.compile(r"^\s*Delete project\s*$"),
        "delete": re.compile(r"^\s*Delete\s*$"),
    }

    def __init__(self, page: Page):
        self._page = page
        self._profile_url = _PROFILE_URL
        self._known_skills: set[str] | None = None

    async def apply(self, update: ProfileUpdate) -> dict[str, Any]:
        await self._resolve_profile_url()
        operations: list[OperationResult] = []

        async def run(section: str, key: str, action: Any) -> None:
            try:
                changed = await action()
                operations.append(
                    OperationResult(section, key, "updated" if changed else "unchanged")
                )
            except Exception as exc:
                operations.append(
                    OperationResult(
                        section, key, "error", f"{type(exc).__name__}: {exc}"
                    )
                )

        headline = update.headline
        if headline is not None:
            await run("headline", "headline", lambda: self._update_headline(headline))
        about = update.about
        if about is not None:
            await run("about", "about", lambda: self._update_about(about))

        for item in update.experience_descriptions:
            await run(
                "experience",
                item.id,
                lambda item=item: self._update_experience_description(
                    item, notify_network=update.notify_network
                ),
            )

        for item in update.projects:
            await run(
                "projects",
                item.name,
                lambda item=item: self._upsert_project(item),
            )

        for project_id in update.remove_project_ids:
            await run(
                "projects",
                project_id,
                lambda project_id=project_id: self._delete_project(project_id),
            )

        for skill in update.skills:
            await run("skills", skill, lambda skill=skill: self._ensure_skill(skill))

        open_to_work = update.open_to_work
        if open_to_work is not None:
            await run(
                "open_to_work",
                "job_preferences",
                lambda: self._update_open_to_work(open_to_work),
            )

        errors = [item.as_dict() for item in operations if item.status == "error"]
        return {
            "url": self._profile_url,
            "status": "partial" if errors else "success",
            "operations": [item.as_dict() for item in operations],
            "errors": errors,
        }

    async def _navigate(self, url: str) -> None:
        for attempt in range(3):
            try:
                await self._page.goto(
                    url, wait_until="domcontentloaded", timeout=45_000
                )
                break
            except PlaywrightError as exc:
                if "net::ERR_ABORTED" not in str(exc) or attempt == 2:
                    raise
                await self._page.wait_for_timeout(500)
        await self._page.wait_for_timeout(1_000)

    async def _resolve_profile_url(self) -> None:
        await self._navigate(_PROFILE_URL)
        parsed = urlparse(self._page.url)
        match = re.search(r"/in/([^/?#]+)", parsed.path)
        if match is None or match.group(1) == "me":
            raise RuntimeError("LinkedIn did not resolve the authenticated profile URL")
        self._profile_url = f"https://www.linkedin.com/in/{match.group(1)}/"

    async def _dialog_with(self, selector: str) -> Locator:
        dialog = (
            self._page.locator('dialog, [role="dialog"]')
            .filter(has=self._page.locator(selector))
            .first
        )
        await dialog.wait_for(state="visible", timeout=_FORM_TIMEOUT_MS)
        return dialog

    async def _save(self, dialog: Locator, button_selector: str | None = None) -> None:
        button = (
            dialog.locator(button_selector).first
            if button_selector is not None
            else dialog.locator("button")
            .filter(has_text=self._ACTION_TEXT["save"])
            .last
        )
        await button.click(timeout=_FORM_TIMEOUT_MS)
        try:
            await dialog.wait_for(state="hidden", timeout=_FORM_TIMEOUT_MS)
        except PlaywrightTimeoutError as exc:
            feedback = dialog.locator('[role="alert"], [role="status"]')
            messages = [
                " ".join((await item.inner_text()).split())
                for item in await feedback.all()
                if await item.is_visible()
            ]
            invalid = await dialog.locator('[aria-invalid="true"]').count()
            summary = " ".join((await dialog.inner_text()).split())[-1_500:]
            detail = (
                f" Visible form feedback: {' | '.join(messages)}." if messages else ""
            )
            raise RuntimeError(
                "LinkedIn did not close the edit form after Save."
                f"{detail} Invalid fields: {invalid}. Form text: {summary}"
            ) from exc
        await asyncio.sleep(0.5)

    async def _update_headline(self, headline: str) -> bool:
        await self._navigate(f"{self._profile_url}edit/intro/")
        dialog = await self._dialog_with('[role="textbox"][contenteditable="true"]')
        field = dialog.locator('[role="textbox"][contenteditable="true"]').first
        current = (await field.inner_text()).strip()
        if current == headline:
            await self._dismiss(dialog)
            return False
        await field.fill(headline)
        await self._save(dialog)
        return True

    async def _update_about(self, about: str) -> bool:
        await self._navigate(f"{self._profile_url}edit/forms/summary/new/")
        dialog = await self._dialog_with('[role="textbox"][contenteditable="true"]')
        field = dialog.locator('[role="textbox"][contenteditable="true"]').first
        current = self._normalize_editor_text(await field.inner_text())
        if current == self._normalize_editor_text(about):
            await self._dismiss(dialog)
            return False
        await field.fill(about)
        await self._save(dialog)
        return True

    async def _update_experience_description(
        self,
        item: ExperienceDescriptionUpdate,
        *,
        notify_network: bool,
    ) -> bool:
        await self._navigate(f"{self._profile_url}details/experience/")
        anchor = self._page.locator(
            f'a[href*="/details/experience/edit/forms/{item.id}/"]'
        ).first
        if await anchor.count() == 0:
            raise ValueError(f"experience id {item.id} was not found")
        await anchor.click(timeout=_FORM_TIMEOUT_MS)
        dialog = await self._dialog_with('[aria-label*="2,000"][role="textbox"]')
        field = dialog.locator('[aria-label*="2,000"][role="textbox"]').first
        current = self._normalize_editor_text(await field.inner_text())
        target = self._normalize_editor_text(item.description)
        if current == target:
            await self._dismiss(dialog)
            return False

        await field.fill(item.description)
        notification = dialog.locator('input[role="switch"]')
        if await notification.count():
            checked = await notification.first.is_checked()
            if checked != notify_network:
                await notification.first.evaluate("element => element.click()")
        await self._save(dialog)
        return True

    async def _upsert_project(self, item: ProjectUpdate) -> bool:
        target_description = item.rendered_description()
        await self._navigate(f"{self._profile_url}details/projects/")
        existing = self._page.locator(
            f'a[aria-label="Edit project {self._css_attribute_value(item.name)}"]'
        )
        if await existing.count():
            await existing.first.click(timeout=_FORM_TIMEOUT_MS)
            dialog = await self._dialog_with('input[type="text"]')
            name_field = dialog.locator('input[type="text"]').first
            description = dialog.locator("textarea").first
            current_name = (await name_field.input_value()).strip()
            current_description = self._normalize_editor_text(
                await description.input_value()
            )
            if (
                current_name == item.name
                and current_description
                == self._normalize_editor_text(target_description)
            ):
                await self._dismiss(dialog)
                return False
        else:
            add = self._page.locator('a[href*="/edit/forms/project/new/"]').first
            if await add.count() == 0:
                raise RuntimeError("LinkedIn did not expose the add-project form")
            await add.click(timeout=_FORM_TIMEOUT_MS)
            dialog = await self._dialog_with('input[type="text"]')
            name_field = dialog.locator('input[type="text"]').first
            description = dialog.locator("textarea").first

        await name_field.fill(item.name)
        await description.fill(target_description)
        await self._save(dialog)
        return True

    async def _delete_project(self, project_id: str) -> bool:
        await self._navigate(f"{self._profile_url}details/projects/")
        anchor = self._page.locator(
            f'a[href*="/details/projects/edit/forms/{project_id}/"]'
        ).first
        if await anchor.count() == 0:
            return False
        await anchor.click(timeout=_FORM_TIMEOUT_MS)
        dialog = await self._dialog_with("textarea")
        delete_button = (
            dialog.locator("button")
            .filter(has_text=self._ACTION_TEXT["delete_project"])
            .last
        )
        await delete_button.click(timeout=_FORM_TIMEOUT_MS)

        confirmation = (
            self._page.locator("dialog")
            .filter(
                has=self._page.locator("button").filter(
                    has_text=self._ACTION_TEXT["delete"]
                )
            )
            .last
        )
        await confirmation.wait_for(state="visible", timeout=_FORM_TIMEOUT_MS)
        await (
            confirmation.locator("button")
            .filter(has_text=self._ACTION_TEXT["delete"])
            .last.click(timeout=_FORM_TIMEOUT_MS)
        )
        await confirmation.wait_for(state="hidden", timeout=_FORM_TIMEOUT_MS)
        return True

    async def _ensure_skill(self, skill: str) -> bool:
        if self._known_skills is None:
            await self._load_known_skills()
        known_skills = self._known_skills
        assert known_skills is not None
        if skill.casefold() in known_skills:
            return False

        if "/details/skills/" not in self._page.url:
            await self._navigate(f"{self._profile_url}details/skills/")
        add = self._page.locator('a[href*="/skills/edit/forms/new/"]').first
        if await add.count() == 0:
            raise RuntimeError("LinkedIn did not expose the add-skill form")
        await add.click(timeout=_FORM_TIMEOUT_MS)
        dialog = await self._dialog_with('input[aria-label="Skill*"]')
        field = dialog.locator('input[aria-label="Skill*"]').first
        await field.fill(skill)
        await self._page.wait_for_timeout(750)

        exact = self._page.locator('[role="option"]').filter(
            has_text=re.compile(rf"^\s*{re.escape(skill)}\s*$", re.IGNORECASE)
        )
        if await exact.count():
            await exact.first.click(timeout=_FORM_TIMEOUT_MS)
        await self._save(dialog)
        known_skills.add(skill.casefold())
        return True

    async def _load_known_skills(self) -> None:
        await self._navigate(f"{self._profile_url}details/skills/")
        main = self._page.locator("main").first
        await main.wait_for(state="visible", timeout=_FORM_TIMEOUT_MS)
        known: set[str] = set()
        unchanged_passes = 0

        for _ in range(50):
            labels = await self._page.locator(
                'a[aria-label^="Edit "][aria-label$=" skill"]'
            ).all()
            before = len(known)
            for anchor in labels:
                label = await anchor.get_attribute("aria-label")
                if label and label.startswith("Edit ") and label.endswith(" skill"):
                    known.add(label[5:-6].strip().casefold())

            if len(known) == before:
                unchanged_passes += 1
            else:
                unchanged_passes = 0
            if unchanged_passes >= 2:
                break

            await main.evaluate("element => element.scrollTop = element.scrollHeight")
            await self._page.wait_for_timeout(500)

        self._known_skills = known

    async def _update_open_to_work(self, update: OpenToWorkUpdate) -> bool:
        await self._navigate(self._profile_url)
        edit = self._page.locator(
            'a[href*="/opportunities/job-opportunities/edit/"]'
        ).first
        if await edit.count() == 0:
            raise RuntimeError(
                "LinkedIn did not expose an existing Open to Work preferences form"
            )
        await edit.click(timeout=_FORM_TIMEOUT_MS)

        title_selector = (
            "#pill-form-component-openToWorkPreferencesFormElement-JOB-TITLES"
        )
        dialog = await self._dialog_with(title_selector)
        changed = False
        try:
            changed |= await self._reconcile_toggle_buttons(
                dialog, list(update.workplace_types)
            )
            changed |= await self._reconcile_pill_fieldset(
                dialog.locator(title_selector), update.target_titles
            )

            on_site_selector = (
                "#pill-form-component-openToWorkPreferencesFormElement-JOB-LOCATIONS"
            )
            if update.on_site_locations:
                fieldset = dialog.locator(on_site_selector)
                await fieldset.wait_for(state="visible", timeout=_FORM_TIMEOUT_MS)
                changed |= await self._reconcile_pill_fieldset(
                    fieldset, update.on_site_locations
                )

            remote_selector = (
                "#pill-form-component-openToWorkPreferencesFormElement-REMOTE-"
                "JOB-LOCATIONS"
            )
            if update.remote_locations:
                fieldset = dialog.locator(remote_selector)
                await fieldset.wait_for(state="visible", timeout=_FORM_TIMEOUT_MS)
                changed |= await self._reconcile_pill_fieldset(
                    fieldset, update.remote_locations
                )

            if not changed:
                await self._dismiss(dialog)
                return False
            await self._page.wait_for_timeout(2_000)
            await self._save(
                dialog,
                'button[data-view-name="open-to-work-job-preferences-save"]',
            )
            return True
        except Exception:
            if await dialog.is_visible():
                try:
                    await self._dismiss(dialog)
                except Exception:
                    pass
            raise

    async def _reconcile_toggle_buttons(
        self, dialog: Locator, desired: list[str]
    ) -> bool:
        changed = False
        desired_set = set(desired)
        for name in ("On-site", "Hybrid", "Remote"):
            button = dialog.locator(
                f'button[role="checkbox"][aria-label="{name}"]'
            ).first
            await button.wait_for(state="visible", timeout=_FORM_TIMEOUT_MS)
            selected = await button.get_attribute("aria-checked") == "true"
            if selected != (name in desired_set):
                await button.click(timeout=_FORM_TIMEOUT_MS)
                changed = True
        return changed

    async def _reconcile_pill_fieldset(
        self, fieldset: Locator, desired: list[str]
    ) -> bool:
        current = [
            (await button.inner_text()).strip()
            for button in await fieldset.locator('button[aria-label^="Remove "]').all()
        ]
        if current == desired:
            return False

        for value in current:
            escaped = self._css_attribute_value(f"Remove {value}")
            remove = fieldset.locator(f'button[aria-label="{escaped}"]').first
            if await remove.count():
                await remove.evaluate("element => element.click()")
                await self._page.wait_for_timeout(500)
        await self._page.wait_for_timeout(500)

        for value in desired:
            add = fieldset.locator("button[data-test-typeahead-cta__button]").first
            await add.click(timeout=_FORM_TIMEOUT_MS)
            field = fieldset.locator('input[role="combobox"]').first
            await field.wait_for(state="visible", timeout=_FORM_TIMEOUT_MS)
            await self._page.wait_for_timeout(250)
            await field.fill(value)
            await self._page.wait_for_timeout(750)
            exact = self._page.locator('[role="option"]:visible').filter(
                has_text=re.compile(rf"^\s*{re.escape(value)}\s*$", re.IGNORECASE)
            )
            if await exact.count() == 0:
                raise ValueError(
                    f"LinkedIn did not return an exact canonical match for {value!r}"
                )
            await exact.first.click(timeout=_FORM_TIMEOUT_MS)
            await self._page.wait_for_timeout(500)

        return True

    async def _dismiss(self, dialog: Locator) -> None:
        dismiss = dialog.locator('button[aria-label="Dismiss"]').first
        if await dismiss.count():
            await dismiss.click()
            await dialog.wait_for(state="hidden", timeout=_FORM_TIMEOUT_MS)

    @staticmethod
    def _normalize_editor_text(value: str) -> str:
        return re.sub(r"\n{3,}", "\n\n", value.replace("\r\n", "\n")).strip()

    @staticmethod
    def _css_attribute_value(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')
