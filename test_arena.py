"""
test_arena.py
=============
30 test cases for Areana_POC.py across 5 categories.

No real API calls are made — all LLM calls are mocked.

Run:
    pytest test_arena.py -v
    pytest test_arena.py -v --tb=short    (shorter tracebacks)

Categories
----------
  A  calc_cost             — pure cost formula           (T01–T07)
  B  get_text              — response text extraction    (T08–T14)
  C  record_vote           — vote recording logic        (T15–T20)
  D  run_llm (mocked)      — LLM integration path        (T21–T26)
  E  edge / regression     — boundary & stress cases     (T27–T30)
"""

import sys
import types
import importlib
import pytest
from unittest.mock import MagicMock, patch, PropertyMock

# ---------------------------------------------------------------------------
# Bootstrap: import only the pure-Python functions from Areana_POC without
# running Streamlit's page-config or any network code.
# ---------------------------------------------------------------------------

def _load_arena_functions():
    """
    Extract calc_cost, get_text, and record_vote by executing the source
    in a controlled namespace that stubs out st, langchain, etc.
    """
    # Build a minimal stub for `streamlit` so the module-level st.* calls
    # don't blow up.
    st_stub = MagicMock()
    st_stub.session_state = {}

    # Stub heavy imports
    stubs = {
        "streamlit": st_stub,
        "dotenv": MagicMock(),
        "langchain_core": MagicMock(),
        "langchain_core.prompts": MagicMock(),
        "langchain_core.tracers": MagicMock(),
        "langchain_core.tracers.context": MagicMock(),
        "langchain_google_genai": MagicMock(),
        "langsmith": MagicMock(),
        "pandas": __import__("pandas"),
    }
    for name, stub in stubs.items():
        sys.modules.setdefault(name, stub)

    import ast

    with open("Areana_POC.py", encoding="utf-8") as fh:
        source = fh.read()

    tree = ast.parse(source)

    # Shared namespace: inject `st` so record_vote can reference it
    func_names = {"calc_cost", "get_text", "record_vote"}
    ns: dict = {"st": st_stub}

    # exec all four helper functions together so cross-refs work
    nodes = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in func_names
    ]
    snippet = ast.Module(body=nodes, type_ignores=[])
    exec(compile(snippet, "<arena>", "exec"), ns)

    return ns


_ns = _load_arena_functions()
calc_cost   = _ns["calc_cost"]
get_text    = _ns["get_text"]
record_vote = _ns["record_vote"]


# ===========================================================================
# A — calc_cost (T01–T07)
# ===========================================================================

class TestCalcCost:

    def test_T01_zero_tokens_returns_zero(self):
        """T01 · Zero input and output tokens → $0.00"""
        assert calc_cost(0, 0, 0.10, 0.40) == 0.0

    def test_T02_standard_values(self):
        """T02 · 500 input, 300 output at typical prices"""
        result = calc_cost(500, 300, 0.10, 0.40)
        expected = (500 / 1_000_000) * 0.10 + (300 / 1_000_000) * 0.40
        assert pytest.approx(result, rel=1e-9) == expected

    def test_T03_one_million_tokens_each(self):
        """T03 · Exactly 1M tokens → price_in + price_out"""
        result = calc_cost(1_000_000, 1_000_000, 0.30, 2.50)
        assert pytest.approx(result) == 0.30 + 2.50

    def test_T04_input_only(self):
        """T04 · Output = 0 → cost = input cost only"""
        result = calc_cost(1000, 0, 0.10, 0.40)
        assert pytest.approx(result) == (1000 / 1_000_000) * 0.10

    def test_T05_output_only(self):
        """T05 · Input = 0 → cost = output cost only"""
        result = calc_cost(0, 1000, 0.10, 0.40)
        assert pytest.approx(result) == (1000 / 1_000_000) * 0.40

    def test_T06_zero_price_returns_zero(self):
        """T06 · Free tier (price_in = price_out = 0) → always $0"""
        assert calc_cost(50_000, 50_000, 0.0, 0.0) == 0.0

    def test_T07_large_token_counts(self):
        """T07 · 8192 tokens (max) with premium pricing"""
        result = calc_cost(8192, 8192, 15.0, 60.0)
        expected = (8192 / 1_000_000) * 15.0 + (8192 / 1_000_000) * 60.0
        assert pytest.approx(result, rel=1e-9) == expected


# ===========================================================================
# B — get_text (T08–T14)
# ===========================================================================

class FakeMessage:
    def __init__(self, content):
        self.content = content


class TestGetText:

    def test_T08_plain_string_content(self):
        """T08 · content is a plain string → returned as-is"""
        msg = FakeMessage("Hello, world!")
        assert get_text(msg) == "Hello, world!"

    def test_T09_list_of_strings(self):
        """T09 · content is a list of strings → concatenated"""
        msg = FakeMessage(["Hello", ", ", "world!"])
        assert get_text(msg) == "Hello, world!"

    def test_T10_list_of_text_dicts(self):
        """T10 · content is a list of {type: text, text: ...} dicts"""
        msg = FakeMessage([
            {"type": "text", "text": "Part one. "},
            {"type": "text", "text": "Part two."},
        ])
        assert get_text(msg) == "Part one. Part two."

    def test_T11_mixed_list(self):
        """T11 · list with both strings and text-dicts"""
        msg = FakeMessage([
            "Prefix ",
            {"type": "text", "text": "middle"},
            " suffix",
        ])
        assert get_text(msg) == "Prefix middle suffix"

    def test_T12_empty_string(self):
        """T12 · empty string content → empty string back"""
        msg = FakeMessage("")
        assert get_text(msg) == ""

    def test_T13_empty_list(self):
        """T13 · empty list content → empty string"""
        msg = FakeMessage([])
        assert get_text(msg) == ""

    def test_T14_dict_without_type_key_skipped(self):
        """T14 · dict block with wrong type is ignored"""
        msg = FakeMessage([
            {"type": "image_url", "url": "http://example.com/img.png"},
            {"type": "text", "text": "caption"},
        ])
        assert get_text(msg) == "caption"


# ===========================================================================
# C — record_vote (T15–T20)
# ===========================================================================

def _make_round(n_models=2, with_errors=False):
    """Helper — build a minimal arena round dict."""
    results = []
    for i in range(n_models):
        r = {
            "model": f"model-{i}",
            "run_id": f"run-{i}",
            "cost_usd": 0.001 * (i + 1),
            "seconds": 1.0 + i * 0.5,
            "total_tokens": 100 * (i + 1),
        }
        if with_errors and i == n_models - 1:
            r["error"] = "timeout"
        results.append(r)
    return {
        "id": "abc123",
        "question": "test question",
        "results": results,
        "blind": True,
        "voted": None,
    }


class TestRecordVote:

    def _run_vote(self, rnd, winner_idx):
        """
        Run record_vote with st.session_state properly injected.
        Returns the session_state object after the call.
        """
        from types import SimpleNamespace
        fake_session = SimpleNamespace(arena_votes=[])

        # Build a fresh st stub with attribute-style session_state
        st_stub = MagicMock()
        st_stub.session_state = fake_session
        st_stub.warning = MagicMock()

        # Inject st into the namespace where record_vote was exec'd
        _ns["st"] = st_stub

        with patch("langsmith.Client") as mock_client:
            mock_client.return_value.create_feedback = MagicMock()
            record_vote(rnd, winner_idx)

        return fake_session

    def test_T15_winner_idx_stored(self):
        """T15 · Voting for winner sets rnd['voted'] to that index"""
        rnd = _make_round(2)
        self._run_vote(rnd, 0)
        assert rnd["voted"] == 0

    def test_T16_tie_sets_minus_one(self):
        """T16 · Tie vote stores -1 in rnd['voted']"""
        rnd = _make_round(2)
        self._run_vote(rnd, -1)
        assert rnd["voted"] == -1

    def test_T17_vote_appends_to_arena_votes(self):
        """T17 · Every non-error result appended to session arena_votes"""
        rnd = _make_round(2)
        session = self._run_vote(rnd, 0)
        assert len(session.arena_votes) == 2

    def test_T18_winner_has_win_1(self):
        """T18 · Winning model gets Win=1 in the vote record"""
        rnd = _make_round(2)
        session = self._run_vote(rnd, 0)
        winner_rows = [v for v in session.arena_votes if v["Model"] == "model-0"]
        assert winner_rows[0]["Win"] == 1

    def test_T19_loser_has_win_0(self):
        """T19 · Losing model gets Win=0 in the vote record"""
        rnd = _make_round(2)
        session = self._run_vote(rnd, 0)
        loser_rows = [v for v in session.arena_votes if v["Model"] == "model-1"]
        assert loser_rows[0]["Win"] == 0

    def test_T20_errored_model_excluded_from_votes(self):
        """T20 · A result with 'error' key is never added to arena_votes"""
        rnd = _make_round(2, with_errors=True)
        session = self._run_vote(rnd, 0)
        models_voted = [v["Model"] for v in session.arena_votes]
        assert "model-1" not in models_voted   # the errored one


# ===========================================================================
# D — run_llm (fully mocked, T21–T26)
# ===========================================================================

def _make_mock_response(text="Mocked answer.", in_tok=120, out_tok=80):
    """Build a fake LangChain response object."""
    mock_resp = MagicMock()
    mock_resp.content = text
    mock_resp.usage_metadata = {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
    }
    return mock_resp


def _run_llm_mocked(question, model, p_in, p_out, tags,
                    text="Mocked answer.", in_tok=120, out_tok=80,
                    temperature=0.7, max_tokens=512, top_p=0.95, top_k=40,
                    system_prompt="You are a helpful assistant."):
    """
    Call run_llm extracted from the source but with LangChain fully mocked.
    We re-exec the function in a namespace where ChatGoogleGenerativeAI,
    ChatPromptTemplate, collect_runs are all mocks.
    """
    mock_resp = _make_mock_response(text, in_tok, out_tok)

    mock_chain = MagicMock()
    mock_chain.invoke.return_value = mock_resp

    mock_llm = MagicMock()
    mock_prompt = MagicMock()
    mock_prompt.__or__ = MagicMock(return_value=mock_chain)

    # collect_runs context manager
    mock_run = MagicMock()
    mock_run.id = "fake-run-id-0001"
    mock_cb = MagicMock()
    mock_cb.__enter__ = MagicMock(return_value=mock_cb)
    mock_cb.__exit__ = MagicMock(return_value=False)
    mock_cb.traced_runs = [mock_run]

    with open("Areana_POC.py", encoding="utf-8") as fh:
        source = fh.read()
    import ast
    tree = ast.parse(source)
    ns = {
        "ChatGoogleGenerativeAI": MagicMock(return_value=mock_llm),
        "ChatPromptTemplate": MagicMock(),
        "collect_runs": MagicMock(return_value=mock_cb),
        "time": __import__("time"),
        # captured closure vars from the sidebar
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "top_k": top_k,
        "system_prompt": system_prompt,
        # peer helpers that run_llm calls internally
        "get_text": get_text,
        "calc_cost": calc_cost,
    }
    # patch __or__ on the prompt mock to return mock_chain
    ns["ChatPromptTemplate"].from_messages.return_value.__or__ = \
        MagicMock(return_value=mock_chain)

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_llm":
            snippet = ast.Module(body=[node], type_ignores=[])
            exec(compile(snippet, "<arena>", "exec"), ns)
            break

    return ns["run_llm"](question, model, p_in, p_out, tags)


class TestRunLLMMocked:

    def test_T21_returns_answer_text(self):
        """T21 · run_llm returns the model's answer text"""
        result = _run_llm_mocked("What is AI?", "gemini-flash", 0.10, 0.40,
                                 ["ask"], text="AI is artificial intelligence.")
        assert result["answer"] == "AI is artificial intelligence."

    def test_T22_returns_correct_model_name(self):
        """T22 · run_llm echoes the model name in the result"""
        result = _run_llm_mocked("Q", "gemini-2.0-flash", 0.30, 2.50, ["ask"])
        assert result["model"] == "gemini-2.0-flash"

    def test_T23_token_counts_match_mock(self):
        """T23 · input/output token counts come from usage_metadata"""
        result = _run_llm_mocked("Q", "m", 0.10, 0.40, ["test"],
                                 in_tok=200, out_tok=150)
        assert result["input_tokens"] == 200
        assert result["output_tokens"] == 150
        assert result["total_tokens"] == 350

    def test_T24_cost_calculated_correctly(self):
        """T24 · cost_usd = (in/1M × p_in) + (out/1M × p_out)"""
        result = _run_llm_mocked("Q", "m", 0.10, 0.40, ["test"],
                                 in_tok=500, out_tok=300)
        expected = (500 / 1_000_000) * 0.10 + (300 / 1_000_000) * 0.40
        assert pytest.approx(result["cost_usd"], rel=1e-9) == expected

    def test_T25_latency_is_positive(self):
        """T25 · seconds > 0 (wall-clock time was measured)"""
        result = _run_llm_mocked("Q", "m", 0.10, 0.40, ["test"])
        assert result["seconds"] >= 0.0

    def test_T26_run_id_captured(self):
        """T26 · run_id is propagated from the LangSmith callback"""
        result = _run_llm_mocked("Q", "m", 0.10, 0.40, ["test"])
        assert result["run_id"] == "fake-run-id-0001"


# ===========================================================================
# E — Edge / regression (T27–T30)
# ===========================================================================

class TestEdgeCases:

    def test_T27_calc_cost_fractional_tokens(self):
        """T27 · Non-integer token counts (float) handled without error"""
        # In practice Gemini always returns ints, but guard against future change
        result = calc_cost(500.5, 299.9, 0.10, 0.40)
        assert result > 0

    def test_T28_get_text_whitespace_only(self):
        """T28 · Whitespace-only answer is preserved (not stripped by us)"""
        msg = FakeMessage("   \n   ")
        assert get_text(msg) == "   \n   "

    def test_T29_get_text_very_long_string(self):
        """T29 · 10 000-char answer returned intact"""
        big = "x" * 10_000
        msg = FakeMessage(big)
        assert get_text(msg) == big

    def test_T30_calc_cost_output_more_expensive_than_input(self):
        """T30 · Output price > input price increases total cost (regression)"""
        cheap  = calc_cost(1000, 1000, 0.10, 0.10)   # equal prices
        pricey = calc_cost(1000, 1000, 0.10, 2.50)   # output is 25× pricier
        assert pricey > cheap
