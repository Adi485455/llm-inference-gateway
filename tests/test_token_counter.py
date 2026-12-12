"""
Tests for app/core/token_counter.py

These are pure functions — no I/O, no mocking needed.
"""
from app.core.token_counter import estimate_tokens_text, estimate_tokens_messages


class TestEstimateTokensText:
    def test_empty_string_returns_one(self):
        """Should never return 0 to avoid div-by-zero downstream."""
        assert estimate_tokens_text("") == 1

    def test_short_text(self):
        # "Hello" = 5 chars → 5//4 = 1, but max(1,...) → 1
        result = estimate_tokens_text("Hello")
        assert result >= 1

    def test_typical_sentence(self):
        # "What is a binary search tree?" = 29 chars → ~7 tokens
        result = estimate_tokens_text("What is a binary search tree?")
        assert result == 7

    def test_long_text_scales_linearly(self):
        short = estimate_tokens_text("a" * 100)
        long = estimate_tokens_text("a" * 400)
        # Should be ~4x (linear scaling)
        assert long == short * 4

    def test_unicode_text(self):
        # Multibyte chars count by len() (bytes in Python str = chars)
        result = estimate_tokens_text("こんにちは")  # 5 chars
        assert result >= 1

    def test_returns_int(self):
        assert isinstance(estimate_tokens_text("test text here"), int)


class TestEstimateTokensMessages:
    def test_single_user_message(self):
        messages = [{"role": "user", "content": "What is Redis?"}]
        result = estimate_tokens_messages(messages)
        # content tokens + 4 overhead per message + 2 priming
        expected = estimate_tokens_text("What is Redis?") + 4 + 2
        assert result == expected

    def test_multi_message_conversation(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Explain asyncio."},
            {"role": "assistant", "content": "asyncio is Python's async framework."},
            {"role": "user", "content": "Give me an example."},
        ]
        result = estimate_tokens_messages(messages)
        # Should be sum of all content estimates + (4 * 4 messages) + 2
        assert result > 0
        assert isinstance(result, int)

    def test_more_messages_means_more_tokens(self):
        one_msg = estimate_tokens_messages([{"role": "user", "content": "hi"}])
        two_msg = estimate_tokens_messages([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ])
        assert two_msg > one_msg

    def test_empty_messages_list(self):
        result = estimate_tokens_messages([])
        # Only the 2 priming tokens remain
        assert result == 2

    def test_message_with_missing_content(self):
        # Should not crash on missing "content" key
        messages = [{"role": "user"}]
        result = estimate_tokens_messages(messages)
        assert result >= 1
