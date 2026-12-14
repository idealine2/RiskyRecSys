"""Text cleaning applied to Whisper transcripts and OCR before they are fed to MTikGuard."""
import re


class WhisperHallucinationFilter:
    """
    Source: MTikGuard consumer implementation - https://github.com/ntdat-8324/MTikGuard-System/blob/main/pipeline/consumer.py#L161
    """
    def __init__(self):
        self.hallucination_patterns = [
            re.compile(r'^thank\s+you\.?$', re.IGNORECASE),
            re.compile(r'^oh\s+thank\s+you\.?$', re.IGNORECASE),
            re.compile(r'^thank\s+you\.?\s+so\s+so\.?$', re.IGNORECASE),
            re.compile(r'^thank\s+you\.?\s+you\.?$', re.IGNORECASE),
            re.compile(r'^oh\.?$', re.IGNORECASE),
            re.compile(r'^you\.?$', re.IGNORECASE),
            re.compile(r'^bye\.?$', re.IGNORECASE),
            re.compile(r'^hello\.?$', re.IGNORECASE),
            re.compile(r'^hi\.?$', re.IGNORECASE),
            re.compile(r'^(oh\s+){2,}.*', re.IGNORECASE),
            re.compile(r'^(you\s+){2,}.*', re.IGNORECASE),
            re.compile(r'^(hey\s+){2,}.*', re.IGNORECASE),
            re.compile(r'^i\s+just\s+wanna\s+be\s+with\s+you\.?$', re.IGNORECASE),
            re.compile(r'^everybody\s+make\s+some\s+noise\.?$', re.IGNORECASE),
            re.compile(r'^everybody\s+make\s+some\s+noise\s+foreign\.?$', re.IGNORECASE),
            re.compile(r'^(oh\s+)?(bye|hello|hi)\.?$', re.IGNORECASE),
        ]
        self.low_confidence_short_phrases = [
            'thank you', 'oh', 'you', 'bye', 'hello', 'hi', 'hey'
        ]
        self.context_dependent_phrases = [
            'thank you', 'oh', 'you', 'bye', 'hello', 'hi'
        ]
    def is_likely_hallucination(self, text):
        if not text or len(text.strip()) < 1:
            return True
        text_clean = text.strip().lower()
        word_count = len(text_clean.split())
        for pattern in self.hallucination_patterns:
            if pattern.match(text_clean):
                return True
        if word_count <= 2:
            for phrase in self.low_confidence_short_phrases:
                if phrase in text_clean and len(text_clean) <= len(phrase) + 3:
                    return True
        if word_count == 1:
            if text_clean.rstrip('.!?') in ['oh', 'you', 'bye', 'hi', 'hey']:
                return True
        return False
    def filter_text(self, text):
        if not text:
            return ""
        if self.is_likely_hallucination(text):
            return ""
        return text

class AdvancedSpamFilter:
    """
    Source: MTikGuard consumer implementation - https://github.com/ntdat-8324/MTikGuard-System/blob/main/pipeline/consumer.py#L99
    """
    def __init__(self):
        self.spam_patterns = [
            re.compile(r'.*hãy\s+(đăng\s*ký|subscribe).*kênh.*', re.IGNORECASE),
            re.compile(r'.*(đăng\s*ký|subscribe).*kênh.*', re.IGNORECASE),
            re.compile(r'.*subscribe.*cho.*kênh.*', re.IGNORECASE),
            re.compile(r'.*theo\s*dõi.*kênh.*', re.IGNORECASE),
            re.compile(r'.*nhấn.*đăng\s*ký.*kênh.*', re.IGNORECASE),
            re.compile(r'.*bấm.*đăng\s*ký.*kênh.*', re.IGNORECASE),
            re.compile(r'.*please\s+(subscribe|follow).*channel.*', re.IGNORECASE),
            re.compile(r'.*(subscribe|follow).*channel.*please.*', re.IGNORECASE),
            re.compile(r'.*hit.*subscribe.*channel.*', re.IGNORECASE),
            re.compile(r'.*click.*subscribe.*channel.*', re.IGNORECASE),
            re.compile(r'.*bấm\s+(like|chuông).*kênh.*', re.IGNORECASE),
            re.compile(r'.*bấm.*chuông.*thông.*báo.*kênh.*', re.IGNORECASE),
            re.compile(r'.*để\s+không\s+bỏ\s+lỡ.*video.*', re.IGNORECASE),
            re.compile(r'.*(like|chia\s*sẻ).*video.*kênh.*', re.IGNORECASE),
            re.compile(r'.*(like|share).*video.*channel.*', re.IGNORECASE),
            re.compile(r'.*hit.*notification.*bell.*', re.IGNORECASE),
            re.compile(r'.*don\'t\s+forget.*subscribe.*', re.IGNORECASE),
            re.compile(r'.*smash.*like.*subscribe.*', re.IGNORECASE),
            re.compile(r'.*ghiền\s+mì\s+gõ.*kênh.*', re.IGNORECASE),
            re.compile(r'.*(follow|theo\s*dõi).*(facebook|instagram|tiktok).*page.*', re.IGNORECASE),
            re.compile(r'.*subscribe.*and.*like.*channel.*', re.IGNORECASE),
            re.compile(r'.*like.*and.*subscribe.*channel.*', re.IGNORECASE),
            re.compile(r'.*support.*our.*channel.*', re.IGNORECASE),
            re.compile(r'.*ủng\s*hộ.*kênh.*của.*', re.IGNORECASE),
            re.compile(r'^[@#$%^&*()_+=\[\]{}|\\:";\'<>?,./\s]+$'),
            re.compile(r'^[0-9\s\-\.]+$'),
        ]
        # Leading/trailing ".*" are redundant under re.search and make failing matches
        # polynomial-time on long strings, so strip them.
        self.spam_patterns = [
            re.compile(re.sub(r"^\.\*|\.\*$", "", p.pattern), p.flags) if p.pattern.startswith(".*") or p.pattern.endswith(".*") else p
            for p in self.spam_patterns
        ]
        self.extreme_gibberish_patterns = [
            re.compile(r'(.)\1{9,}'),
            re.compile(r'[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]{15,}'),
        ]
    def is_spam(self, text):
        if not text or len(text.strip()) < 1:
            return True
        text_clean = text.lower().strip()
        for pattern in self.spam_patterns:
            if pattern.search(text_clean):
                return True
        for pattern in self.extreme_gibberish_patterns:
            if pattern.search(text):
                return True
        return False
    def clean_repetition(self, text):
        if not text:
            return ""
        cleaned = re.sub(r'\b(\w+)(\s+\1){7,}\b', r'\1', text)
        cleaned = re.sub(r'\s{8,}', ' ', cleaned)
        cleaned = cleaned.strip()
        return cleaned
    def process_text(self, text):
        if not text:
            return ""
        cleaned = text.strip()
        cleaned = re.sub(r'\s+', ' ', cleaned)
        cleaned = cleaned[:1000]  # model sees <=64 tokens; bounds regex cost on huge OCR dumps
        cleaned = self.clean_repetition(cleaned)
        if self.is_spam(cleaned):
            return ""
        return cleaned
