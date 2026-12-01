import json
import sys
import types as pytypes
import unittest
from unittest.mock import AsyncMock, MagicMock


def _install_stubs():
    """Install lightweight stubs for optional runtime deps (httpx, google.genai) if absent."""
    if "httpx" not in sys.modules:
        httpx_mod = pytypes.ModuleType("httpx")

        class _AsyncClient:
            pass

        httpx_mod.AsyncClient = _AsyncClient
        sys.modules["httpx"] = httpx_mod

    if "google" not in sys.modules:
        google_mod = pytypes.ModuleType("google")
        sys.modules["google"] = google_mod

    if "google.genai" not in sys.modules:
        genai_mod = pytypes.ModuleType("google.genai")
        types_mod = pytypes.ModuleType("google.genai.types")

        class _GenerateContentConfig:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class _HttpOptions:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class _Client:
            pass

        types_mod.GenerateContentConfig = _GenerateContentConfig
        types_mod.HttpOptions = _HttpOptions
        genai_mod.types = types_mod
        genai_mod.Client = _Client
        sys.modules["google.genai"] = genai_mod
        sys.modules["google.genai.types"] = types_mod
        sys.modules["google"].genai = genai_mod


_install_stubs()

import _prompts as prompts  # noqa: E402
import _simulate_chat as sim  # noqa: E402


def _make_genai_client(responses: list[str]) -> MagicMock:
    client = MagicMock()
    side_effects = [MagicMock(text=text) for text in responses]
    client.aio.models.generate_content = AsyncMock(side_effect=side_effects)
    return client


class _FakeStreamResponse:
    def __init__(self, status_code: int, lines: list[str]):
        self.status_code = status_code
        self._lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakeHttpClient:
    def __init__(self, bot_replies: list[str]):
        self.requests: list[dict] = []
        self._bot_replies = list(bot_replies)

    def stream(self, method: str, url: str, json: dict):
        self.requests.append({"method": method, "url": url, "json": json})
        reply = self._bot_replies.pop(0) if self._bot_replies else "Hallo!"
        payload = json_dumps_line({"type": "content", "content": reply})
        return _FakeStreamResponse(200, [payload])


def json_dumps_line(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False)


class OpeningGreetingTests(unittest.IsolatedAsyncioTestCase):
    def test_build_opening_prompt_languages_and_topic_hint(self):
        de_prompt = sim._build_opening_prompt(language="de")
        self.assertIn("Eröffnungsnachricht", de_prompt)
        self.assertIn("EHR", de_prompt)
        self.assertIn("NICHT mit 'fertig'", de_prompt)

        en_prompt = sim._build_opening_prompt(
            language="en", initial_question="Should I stop Olaparib?"
        )
        self.assertIn("opening greeting", en_prompt)
        self.assertIn("Should I stop Olaparib?", en_prompt)
        self.assertIn("Do NOT reply with 'fertig'", en_prompt)

        ru_prompt = sim._build_opening_prompt(
            language="ru", initial_question="Стоит ли продолжать лечение?"
        )
        self.assertIn("приветственное сообщение", ru_prompt)
        self.assertIn("Стоит ли продолжать лечение?", ru_prompt)

        fallback_prompt = sim._build_opening_prompt(language="fr")
        self.assertEqual(fallback_prompt, de_prompt)

    async def test_generate_opening_greeting_uses_ehr_and_profile_and_cleans_prefix(self):
        client = _make_genai_client(
            ['**Patient:** "Hallo, ich bin Sarah, 34. Seit Olaparib bin ich ständig müde."']
        )
        ehr = '{"Patient": {"name": "Sarah Levi"}}'
        profile = "Visual artist in Munich dealing with Olaparib brain fog."

        greeting = await sim._generate_opening_greeting(
            profile=profile,
            ehr=ehr,
            client=client,
            language="de",
        )

        self.assertEqual(
            greeting,
            "Hallo, ich bin Sarah, 34. Seit Olaparib bin ich ständig müde.",
        )
        call_kwargs = client.aio.models.generate_content.await_args.kwargs
        self.assertIn(profile, call_kwargs["config"].system_instruction)
        self.assertIn(ehr, call_kwargs["config"].system_instruction)
        self.assertIn("Eröffnungsnachricht", call_kwargs["contents"])

    async def test_generate_opening_greeting_regenerates_when_too_long(self):
        long_greeting = "Hallo, ich bin Sarah. " + ("x" * 350)
        short_greeting = "Hallo, ich bin Sarah, 34. Ich mache mir Sorgen wegen Olaparib."
        client = _make_genai_client([long_greeting, short_greeting])

        result = await sim._generate_opening_greeting(
            profile="Profile text",
            ehr='{"id": "sarah"}',
            client=client,
            language="de",
            threshold=120,
        )

        self.assertEqual(result, short_greeting)
        self.assertEqual(client.aio.models.generate_content.await_count, 2)
        regen_prompt = client.aio.models.generate_content.await_args_list[1].kwargs[
            "contents"
        ]
        self.assertIn("Eröffnungsnachricht", regen_prompt)
        self.assertIn("Antworte NICHT mit 'fertig'", regen_prompt)

    async def test_generate_response_delegates_to_opening_when_history_empty(self):
        client = _make_genai_client(["Hi, I'm Sarah and I'm worried about my scans."])

        result = await sim._generate_response(
            profile="Profile text",
            ehr='{"id": "sarah"}',
            client=client,
            history="",
            language="en",
        )

        self.assertEqual(result, "Hi, I'm Sarah and I'm worried about my scans.")
        prompt = client.aio.models.generate_content.await_args.kwargs["contents"]
        self.assertIn("opening greeting", prompt)

    async def test_generate_loop_starts_with_opening_greeting_and_uses_seed_question(self):
        genai_client = _make_genai_client(
            [
                "Hallo, ich bin Sarah, 34, nach Brustkrebs. Ich habe Angst vor meinem nächsten Scan.",
                "Danke, das hilft mir etwas. Was kann ich gegen die Müdigkeit tun?",
                "fertig",
            ]
        )
        http_client = _FakeHttpClient(
            [
                "Hallo Sarah, ich verstehe Ihre Sorge gut. Erzählen Sie mir gern mehr.",
                "Bei Müdigkeit unter Olaparib lohnt sich ein Blick auf Ihre Blutwerte.",
            ]
        )

        result = await sim._generate(
            client=http_client,
            ehr_hint='{"name": "Sarah Levi", "condition": "TNBC"}',
            profiles=["Sarah is a 34-year-old artist struggling with Olaparib."],
            genai_client=genai_client,
            questions=["Why do I have to wait 3 months for a scan?"],
            language="de",
        )

        # Turn 1 must be the LLM-generated opening greeting (not raw English seed question)
        self.assertEqual(len(result["chat_history"]), 4)
        self.assertEqual(result["chat_history"][0]["role"], "user")
        self.assertIn("Sarah", result["chat_history"][0]["text"])
        self.assertEqual(len(http_client.requests), 2)
        self.assertTrue(http_client.requests[0]["json"]["is_first_interaction"])
        self.assertIsNone(http_client.requests[0]["json"]["history"])
        self.assertFalse(http_client.requests[1]["json"]["is_first_interaction"])

        # First LLM call received the opening prompt with the sampled question as topic hint
        first_llm_prompt = genai_client.aio.models.generate_content.await_args_list[
            0
        ].kwargs["contents"]
        self.assertIn("Eröffnungsnachricht", first_llm_prompt)
        self.assertIn("Why do I have to wait 3 months for a scan?", first_llm_prompt)

        # Second LLM call used the follow-up prompt containing the opening greeting in history
        second_llm_prompt = genai_client.aio.models.generate_content.await_args_list[
            1
        ].kwargs["contents"]
        self.assertIn("Bisheriger Gesprächsverlauf:", second_llm_prompt)
        self.assertIn("Patient: Hallo, ich bin Sarah", second_llm_prompt)

    def test_prompts_steer_patient_to_clinical_content_only(self):
        # System instruction excludes scheduling, blood draws, clinic visits, pre-approval, indication letters, secretary
        sys_prompt = prompts._PROMPT_SIMULATE_STEP1
        for expected in (
            "Blutabnahme",
            "Klinik",
            "Kostenübernahmeanträge",
            "Indikationsschreiben",
            "Sekretariat",
        ):
            self.assertIn(expected, sys_prompt)

        # Follow-up prompt reinforces clinical-only content
        for expected in (
            "Blutabnahme",
            "Klinik",
            "Kostenübernahmeantrag",
            "Indikationsschreiben",
            "Sekretariat",
        ):
            self.assertIn(expected, prompts._PROMPT_SIMULATE_STEP2)

        # Opening prompts (de, en, ru) reinforce clinical-only content
        en_opening = sim._build_opening_prompt(language="en")
        for expected in (
            "blood draws",
            "clinic",
            "pre-approval requests",
            "indication letters",
            "secretary's office",
        ):
            self.assertIn(expected, en_opening)

        de_opening = sim._build_opening_prompt(language="de")
        self.assertIn("Indikationsschreiben", de_opening)
        self.assertIn("Sekretariat", de_opening)

        ru_opening = sim._build_opening_prompt(language="ru")
        self.assertIn("секретариат", ru_opening)
        self.assertIn("клинику", ru_opening)

        # Regeneration prompts (both opening and follow-up) reinforce clinical-only content
        for is_opening in (True, False):
            en_regen = sim._build_regeneration_prompt(
                history_str="Patient: Hi",
                previous_replica="x" * 350,
                threshold=300,
                language="en",
                is_opening=is_opening,
            )
            self.assertIn("pre-approval requests", en_regen)
            self.assertIn("indication letters", en_regen)
            self.assertIn("secretary's office", en_regen)
            self.assertIn("blood draws", en_regen)

            de_regen = sim._build_regeneration_prompt(
                history_str="Patient: Hallo",
                previous_replica="x" * 350,
                threshold=300,
                language="de",
                is_opening=is_opening,
            )
            self.assertIn("Indikationsschreiben", de_regen)
            self.assertIn("Sekretariat", de_regen)
            self.assertIn("Blutabnahme", de_regen)


if __name__ == "__main__":
    unittest.main()
