import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from rapidfuzz import fuzz
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer

from app.services.text_processor import TextProcessor


_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
_INDUSTRY_TAXONOMY_PATH = os.path.join(_DATA_DIR, "industry_taxonomy.json")


def strip_accents(text: str) -> str:
    """Chuyển văn bản tiếng Việt sang dạng không dấu (giữ nguyên ký tự kỹ thuật +, #, .)."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", text)
    norm = norm.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", norm)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def normalize_for_match(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", TextProcessor.normalize_unicode(text).lower()).strip()


def extract_years_from_text(text: str, parsed_years: Optional[float] = None) -> Optional[float]:
    if parsed_years is not None and parsed_years >= 0:
        return round(float(parsed_years), 1)
    if not text:
        return None
    matches = re.findall(
        r"(?i)(\d+(?:[.,]\d+)?)\s*\+?\s*(?:năm|years?|yrs?)\s*(?:kinh\s*nghiệm|of\s+experience|exp|làm\s*việc)?",
        text,
    )
    valid: List[float] = []
    for m in matches:
        try:
            v = float(m.replace(",", "."))
            if 0.0 < v <= 40.0:
                valid.append(v)
        except ValueError:
            continue
    if valid:
        return round(max(valid), 1)
    months = re.findall(
        r"(?i)(\d+)\s*(?:tháng|months?)\s*(?:kinh\s*nghiệm|of\s+experience|thực\s*tập)?",
        text,
    )
    if months:
        try:
            m_max = max(int(m) for m in months if 0 < int(m) <= 120)
            return round(m_max / 12.0, 1)
        except ValueError:
            pass
    return None


@dataclass
class IndustryDefinition:
    id: str
    name: str
    aliases: List[str]
    semantic_description: str
    job_titles: List[str]
    core_skills: List[str]
    tools_and_tech: List[str]
    context_keywords: List[str]
    # Precompiled regexes: (canonical_term, accented_pattern, folded_pattern)
    title_patterns: List[Tuple[str, re.Pattern, re.Pattern]] = field(default_factory=list)
    core_skill_patterns: List[Tuple[str, re.Pattern, re.Pattern]] = field(default_factory=list)
    tool_patterns: List[Tuple[str, re.Pattern, re.Pattern]] = field(default_factory=list)
    context_patterns: List[Tuple[str, re.Pattern, re.Pattern]] = field(default_factory=list)


@dataclass
class IndustryMatchResult:
    industry_id: str
    industry_name: str
    overall_score: int
    semantic_score: int
    skill_score: int
    title_score: int
    experience_context_score: int
    matched_skills: List[str]
    matched_titles: List[str]
    matched_context: List[str]
    match_level: str
    reason: str
    is_match: bool


class IndustryMatcher:
    """
    Hệ thống nhận diện và chấm điểm mức độ phù hợp giữa CV và Ngành nghề đa lĩnh vực.
    Kết hợp 4 thành phần:
    - Semantic Similarity (TF-IDF + LSA Dense Embedding với mở rộng khái niệm song ngữ Việt-Anh)
    - Skill Matching (có trọng số đặc thù ngành & giảm nhiễu kỹ năng phổ thông)
    - Job Title Matching (nhận diện chức danh Việt/Anh, từ đồng nghĩa & fuzzy matching)
    - Experience & Context Relevance (kinh nghiệm thực tế + ngữ cảnh + kiểm soát nhiễu chéo ngành)
    """

    DEFAULT_WEIGHTS: Dict[str, float] = {
        "semantic": 0.25,
        "skill": 0.35,
        "title": 0.25,
        "experience_context": 0.15,
    }
    DEFAULT_MATCH_THRESHOLD = 35

    def __init__(self, taxonomy_path: str = _INDUSTRY_TAXONOMY_PATH):
        with open(taxonomy_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.generic_skills: Set[str] = {
            normalize_for_match(s) for s in data.get("generic_skills", [])
        }
        self.generic_skills_folded: Set[str] = {
            strip_accents(s) for s in self.generic_skills
        }
        self.skill_aliases: Dict[str, str] = {
            normalize_for_match(k): normalize_for_match(v)
            for k, v in data.get("skill_aliases", {}).items()
        }

        self.industries: List[IndustryDefinition] = []
        self._alias_to_industry: Dict[str, IndustryDefinition] = {}

        for raw in data.get("industries", []):
            ind = IndustryDefinition(
                id=raw["id"],
                name=raw["name"],
                aliases=[normalize_for_match(a) for a in raw.get("aliases", [])],
                semantic_description=raw.get("semantic_description", ""),
                job_titles=[normalize_for_match(t) for t in raw.get("job_titles", [])],
                core_skills=[normalize_for_match(s) for s in raw.get("core_skills", [])],
                tools_and_tech=[normalize_for_match(s) for s in raw.get("tools_and_tech", [])],
                context_keywords=[normalize_for_match(c) for c in raw.get("context_keywords", [])],
            )
            ind.title_patterns = self._compile_patterns(ind.job_titles)
            ind.core_skill_patterns = self._compile_patterns(ind.core_skills)
            ind.tool_patterns = self._compile_patterns(ind.tools_and_tech)
            ind.context_patterns = self._compile_patterns(ind.context_keywords)

            self.industries.append(ind)
            self._register_industry_aliases(ind)

        # Tính độ đặc thù (specificity) của từng kỹ năng trên toàn bộ ngành nghề
        self._skill_industry_freq: Dict[str, int] = {}
        for ind in self.industries:
            seen_in_ind = set(ind.core_skills) | set(ind.tools_and_tech)
            for sk in seen_in_ind:
                self._skill_industry_freq[sk] = self._skill_industry_freq.get(sk, 0) + 1

        # Map ngược từ skill / title -> các khái niệm ngành để mở rộng ngữ nghĩa (Concept Expansion)
        self._concept_expansion: Dict[str, str] = {}
        for ind in self.industries:
            ind_concept = f"{ind.name} {strip_accents(ind.name)} {ind.semantic_description}"
            for tok in ind.job_titles + ind.core_skills:
                existing = self._concept_expansion.get(tok, "")
                if ind.name not in existing:
                    self._concept_expansion[tok] = (existing + " " + ind_concept).strip()

        # Huấn luyện không gian TF-IDF + LSA Embedding một lần khi khởi động
        self._vectorizer, self._svd, self._normalizer, self._ind_tfidf, self._ind_lsa = (
            self._build_semantic_space()
        )

    @staticmethod
    def _compile_patterns(terms: List[str]) -> List[Tuple[str, re.Pattern, re.Pattern]]:
        compiled: List[Tuple[str, re.Pattern, re.Pattern]] = []
        seen: Set[str] = set()
        for term in sorted(terms, key=len, reverse=True):
            if not term or term in seen:
                continue
            seen.add(term)
            escaped = re.escape(term)
            pat_acc = re.compile(
                rf"(?<![a-z0-9à-ỹ+#.]){escaped}(?![a-z0-9à-ỹ+#]|\.[a-z0-9à-ỹ])",
                re.IGNORECASE,
            )
            folded = strip_accents(term)
            escaped_folded = re.escape(folded)
            pat_fold = re.compile(
                rf"(?<![a-z0-9+#.]){escaped_folded}(?![a-z0-9+#]|\.[a-z0-9])",
                re.IGNORECASE,
            )
            compiled.append((term, pat_acc, pat_fold))
        return compiled

    def _register_industry_aliases(self, ind: IndustryDefinition) -> None:
        keys = {
            normalize_for_match(ind.id),
            normalize_for_match(ind.name),
            strip_accents(normalize_for_match(ind.name)),
        }
        for alias in ind.aliases:
            keys.add(alias)
            keys.add(strip_accents(alias))
        for k in keys:
            if k:
                self._alias_to_industry[k] = ind

    def resolve_industry(self, industry_query: str) -> Optional[IndustryDefinition]:
        if not industry_query or not industry_query.strip():
            return None
        norm = normalize_for_match(industry_query)
        folded = strip_accents(norm)
        if norm in self._alias_to_industry:
            return self._alias_to_industry[norm]
        if folded in self._alias_to_industry:
            return self._alias_to_industry[folded]

        # Fuzzy fallback cho tên ngành gần đúng
        best_ind: Optional[IndustryDefinition] = None
        best_score = 0.0
        for alias, ind in self._alias_to_industry.items():
            score = fuzz.token_set_ratio(folded, strip_accents(alias))
            if score > best_score:
                best_score = score
                best_ind = ind
        if best_score >= 82.0:
            return best_ind
        return None

    def _build_industry_document(self, ind: IndustryDefinition) -> str:
        parts = [
            ind.name,
            ind.name,
            " ".join(ind.aliases),
            ind.semantic_description,
            " ".join(ind.job_titles),
            " ".join(ind.core_skills),
            " ".join(ind.tools_and_tech),
            " ".join(ind.context_keywords),
        ]
        accented = " ".join(parts)
        return f"{accented} {strip_accents(accented)}"

    def _build_semantic_space(self):
        docs = [self._build_industry_document(ind) for ind in self.industries]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[\w+#.-]+\b",
        )
        tfidf_matrix = vectorizer.fit_transform(docs)
        n_components = min(14, max(2, len(self.industries) - 1), tfidf_matrix.shape[1] - 1)
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        normalizer = Normalizer(copy=False)
        lsa_matrix = normalizer.fit_transform(svd.fit_transform(tfidf_matrix))
        return vectorizer, svd, normalizer, tfidf_matrix, lsa_matrix

    def normalize_skill(self, skill: str) -> str:
        norm = normalize_for_match(skill)
        return self.skill_aliases.get(norm, norm)

    def _skill_specificity_weight(self, skill: str, base_weight: float) -> float:
        folded = strip_accents(skill)
        if skill in self.generic_skills or folded in self.generic_skills_folded:
            return 0.15
        freq = self._skill_industry_freq.get(skill, 1)
        if freq <= 1:
            return base_weight
        if freq == 2:
            return base_weight * 0.80
        return base_weight * 0.55

    def _build_cv_profile_signals(
        self,
        raw_text: str,
        summary: Optional[str] = None,
        parsed_skills: Optional[List[str]] = None,
        parsed_titles: Optional[List[str]] = None,
        parsed_years: Optional[float] = None,
    ) -> dict:
        combined = "\n".join(p for p in [summary or "", raw_text or ""] if p and p.strip())
        norm_text = normalize_for_match(combined)
        folded_text = strip_accents(norm_text)

        norm_skills: List[str] = []
        seen_skills: Set[str] = set()
        for sk in parsed_skills or []:
            nsk = self.normalize_skill(sk)
            if nsk and nsk not in seen_skills:
                seen_skills.add(nsk)
                norm_skills.append(nsk)

        norm_titles: List[str] = []
        seen_titles: Set[str] = set()
        for jt in parsed_titles or []:
            njt = normalize_for_match(jt)
            if njt and njt not in seen_titles:
                seen_titles.add(njt)
                norm_titles.append(njt)

        years = extract_years_from_text(combined, parsed_years)

        # Mở rộng ngữ nghĩa (Concept Expansion) từ kỹ năng & chức danh có trong CV
        expansion_chunks: List[str] = []
        for sk in norm_skills:
            if sk in self._concept_expansion:
                expansion_chunks.append(self._concept_expansion[sk])
        for jt in norm_titles:
            if jt in self._concept_expansion:
                expansion_chunks.append(self._concept_expansion[jt])

        # Quét nhanh các thuật ngữ chính trong text để mở rộng ngữ nghĩa ngay cả khi parsed_profile rỗng
        for ind in self.industries:
            for term, pat_acc, pat_fold in ind.title_patterns[:15]:
                if pat_acc.search(norm_text) or pat_fold.search(folded_text):
                    if term in self._concept_expansion:
                        expansion_chunks.append(self._concept_expansion[term])
                    break
            for term, pat_acc, pat_fold in ind.core_skill_patterns[:20]:
                if pat_acc.search(norm_text) or pat_fold.search(folded_text):
                    if term in self._concept_expansion:
                        expansion_chunks.append(self._concept_expansion[term])

        expanded_doc = " ".join(
            [
                norm_text,
                folded_text,
                " ".join(norm_skills),
                " ".join(norm_titles),
                " ".join(expansion_chunks[:6]),
            ]
        ).strip()

        return {
            "norm_text": norm_text,
            "folded_text": folded_text,
            "norm_skills": norm_skills,
            "norm_titles": norm_titles,
            "years": years,
            "expanded_doc": expanded_doc,
        }

    def compute_cv_embedding(
        self,
        raw_text: str,
        summary: Optional[str] = None,
        parsed_skills: Optional[List[str]] = None,
        parsed_titles: Optional[List[str]] = None,
    ) -> List[float]:
        """Tính vector embedding cô đọng (LSA L2-normalized) để lưu 1 lần vào PostgreSQL."""
        signals = self._build_cv_profile_signals(
            raw_text=raw_text,
            summary=summary,
            parsed_skills=parsed_skills,
            parsed_titles=parsed_titles,
        )
        if not signals["expanded_doc"]:
            return [0.0] * self._ind_lsa.shape[1]
        tfidf_vec = self._vectorizer.transform([signals["expanded_doc"]])
        lsa_vec = self._normalizer.transform(self._svd.transform(tfidf_vec))[0]
        return [round(float(x), 6) for x in lsa_vec]

    def _score_industry_raw(
        self,
        ind_idx: int,
        ind: IndustryDefinition,
        signals: dict,
        cv_tfidf,
        cv_lsa: np.ndarray,
    ) -> Tuple[int, int, int, int, float, List[str], List[str], List[str]]:
        norm_text = signals["norm_text"]
        folded_text = signals["folded_text"]
        parsed_skills = set(signals["norm_skills"])
        parsed_skills_folded = {strip_accents(s) for s in parsed_skills}
        parsed_titles = signals["norm_titles"]
        years = signals["years"]

        # 1. Semantic Similarity (TF-IDF + LSA Embedding)
        sim_tfidf = float(cosine_similarity(cv_tfidf, self._ind_tfidf[ind_idx : ind_idx + 1])[0][0])
        sim_lsa = float(np.dot(cv_lsa, self._ind_lsa[ind_idx]))
        sim_lsa = max(0.0, min(1.0, sim_lsa))

        tfidf_scaled = min(1.0, sim_tfidf / 0.28)
        lsa_scaled = min(1.0, sim_lsa / 0.72)
        semantic_score = int(round((0.55 * tfidf_scaled + 0.45 * lsa_scaled) * 100.0))

        # 2. Skill Matching (có trọng số đặc thù ngành & đường cong bão hòa)
        matched_skills: List[str] = []
        weighted_skill_hits = 0.0
        core_hits_count = 0

        for skill_name, pat_acc, pat_fold in ind.core_skill_patterns:
            folded_sk = strip_accents(skill_name)
            in_parsed = (skill_name in parsed_skills) or (folded_sk in parsed_skills_folded)
            in_text = bool(pat_acc.search(norm_text) or pat_fold.search(folded_text))
            if in_parsed or in_text:
                matched_skills.append(skill_name)
                weighted_skill_hits += self._skill_specificity_weight(skill_name, 1.0)
                core_hits_count += 1

        for tool_name, pat_acc, pat_fold in ind.tool_patterns:
            folded_tl = strip_accents(tool_name)
            in_parsed = (tool_name in parsed_skills) or (folded_tl in parsed_skills_folded)
            in_text = bool(pat_acc.search(norm_text) or pat_fold.search(folded_text))
            if in_parsed or in_text:
                if tool_name not in matched_skills:
                    matched_skills.append(tool_name)
                weighted_skill_hits += self._skill_specificity_weight(tool_name, 0.65)

        # Kiểm tra alias trong parsed_skills nếu chưa match qua pattern
        for sk in parsed_skills:
            if sk in ind.core_skills and sk not in matched_skills:
                matched_skills.append(sk)
                weighted_skill_hits += self._skill_specificity_weight(sk, 1.0)
                core_hits_count += 1
            elif sk in ind.tools_and_tech and sk not in matched_skills:
                matched_skills.append(sk)
                weighted_skill_hits += self._skill_specificity_weight(sk, 0.65)

        if weighted_skill_hits > 0:
            skill_ratio = 1.0 - math.exp(-weighted_skill_hits / 2.2)
            skill_score = min(100, int(round(skill_ratio * 100.0)))
        else:
            skill_score = 0

        # 3. Job Title Matching (Việt/Anh + đồng nghĩa + fuzzy)
        matched_titles: List[str] = []
        best_title_ratio = 0.0
        title_search_space = " | ".join(parsed_titles + [norm_text[:600]])
        title_search_folded = strip_accents(title_search_space)

        for title_name, pat_acc, pat_fold in ind.title_patterns:
            if pat_acc.search(title_search_space) or pat_fold.search(title_search_folded):
                matched_titles.append(title_name)
                best_title_ratio = 1.0
                if len(matched_titles) >= 3:
                    break

        if best_title_ratio == 0.0 and parsed_titles:
            for pt in parsed_titles:
                pt_folded = strip_accents(pt)
                for ind_title in ind.job_titles:
                    fz = fuzz.token_set_ratio(pt_folded, strip_accents(ind_title))
                    if fz >= 86:
                        matched_titles.append(ind_title)
                        best_title_ratio = max(best_title_ratio, min(0.92, fz / 100.0))
                        break

        title_score = int(round(best_title_ratio * 100.0))

        # 4. Experience & Context Relevance
        matched_context: List[str] = []
        for ctx_name, pat_acc, pat_fold in ind.context_patterns:
            if pat_acc.search(norm_text) or pat_fold.search(folded_text):
                matched_context.append(ctx_name)
                if len(matched_context) >= 5:
                    break

        domain_signal_strength = (
            weighted_skill_hits + (1.5 if best_title_ratio >= 0.8 else 0.0) + 0.5 * len(matched_context)
        )
        ctx_ratio = min(1.0, len(matched_context) / 3.0) if matched_context else 0.0

        exp_bonus = 0.0
        if years is not None and years > 0 and domain_signal_strength >= 0.6:
            exp_bonus = min(1.0, years / 4.0) * 0.30

        experience_context_score = min(100, int(round((ctx_ratio * 0.70 + exp_bonus) * 100.0)))

        return (
            semantic_score,
            skill_score,
            title_score,
            experience_context_score,
            domain_signal_strength,
            matched_skills[:10],
            matched_titles[:5],
            matched_context[:5],
        )

    def _compute_composite_score(
        self,
        semantic_score: int,
        skill_score: int,
        title_score: int,
        exp_ctx_score: int,
        domain_strength: float,
        max_other_strength: float,
        weights: Dict[str, float],
    ) -> int:
        base = (
            weights["semantic"] * semantic_score
            + weights["skill"] * skill_score
            + weights["title"] * title_score
            + weights["experience_context"] * exp_ctx_score
        )

        # Hỗ trợ ứng viên chuyên môn rõ rệt (chỉ có chức danh mạnh hoặc chỉ có nhiều kỹ năng mạnh)
        specialist_peak = max(title_score, skill_score)
        if specialist_peak >= 65 and domain_strength >= 0.8:
            base = max(base, 0.65 * specialist_peak + 0.20 * semantic_score)

        # Kiểm soát nhiễu chéo ngành: nếu ngành khác áp đảo (> 2.5x) và ngành này không có title/kỹ năng cốt lõi
        if max_other_strength > 0 and domain_strength < 1.2 and max_other_strength >= domain_strength * 2.5:
            if title_score == 0:
                base *= 0.45

        return max(0, min(100, int(round(base))))

    def evaluate_cv_industries(
        self,
        raw_text: str,
        summary: Optional[str] = None,
        parsed_skills: Optional[List[str]] = None,
        parsed_titles: Optional[List[str]] = None,
        parsed_years: Optional[float] = None,
        cv_embedding: Optional[List[float]] = None,
        weights: Optional[Dict[str, float]] = None,
        threshold: int = DEFAULT_MATCH_THRESHOLD,
    ) -> List[IndustryMatchResult]:
        w = weights or self.DEFAULT_WEIGHTS
        signals = self._build_cv_profile_signals(
            raw_text=raw_text,
            summary=summary,
            parsed_skills=parsed_skills,
            parsed_titles=parsed_titles,
            parsed_years=parsed_years,
        )
        if not signals["expanded_doc"]:
            return []

        cv_tfidf = self._vectorizer.transform([signals["expanded_doc"]])
        if cv_embedding and len(cv_embedding) == self._ind_lsa.shape[1]:
            cv_lsa = np.asarray(cv_embedding, dtype=float)
            norm = np.linalg.norm(cv_lsa)
            if norm > 0:
                cv_lsa = cv_lsa / norm
        else:
            cv_lsa = self._normalizer.transform(self._svd.transform(cv_tfidf))[0]

        raw_evals = []
        for idx, ind in enumerate(self.industries):
            raw_evals.append(
                (idx, ind, self._score_industry_raw(idx, ind, signals, cv_tfidf, cv_lsa))
            )

        strengths = [ev[2][4] for ev in raw_evals]
        results: List[IndustryMatchResult] = []

        for idx, ind, raw in raw_evals:
            (
                sem_s,
                sk_s,
                ti_s,
                ec_s,
                strength,
                m_skills,
                m_titles,
                m_ctx,
            ) = raw
            max_other = max((s for i, s in enumerate(strengths) if i != idx), default=0.0)
            overall = self._compute_composite_score(
                semantic_score=sem_s,
                skill_score=sk_s,
                title_score=ti_s,
                exp_ctx_score=ec_s,
                domain_strength=strength,
                max_other_strength=max_other,
                weights=w,
            )

            match_level = (
                "Phù hợp cao"
                if overall >= 65
                else ("Phù hợp" if overall >= threshold else "Không phù hợp")
            )
            reason = self._build_reason(
                ind.name, overall, m_titles, m_skills, signals["years"], m_ctx, threshold
            )
            results.append(
                IndustryMatchResult(
                    industry_id=ind.id,
                    industry_name=ind.name,
                    overall_score=overall,
                    semantic_score=sem_s,
                    skill_score=sk_s,
                    title_score=ti_s,
                    experience_context_score=ec_s,
                    matched_skills=m_skills,
                    matched_titles=m_titles,
                    matched_context=m_ctx,
                    match_level=match_level,
                    reason=reason,
                    is_match=overall >= threshold,
                )
            )

        results.sort(key=lambda r: (r.overall_score, r.skill_score, r.title_score), reverse=True)
        return results

    def match_single_industry(
        self,
        industry_query: str,
        raw_text: str,
        summary: Optional[str] = None,
        parsed_skills: Optional[List[str]] = None,
        parsed_titles: Optional[List[str]] = None,
        parsed_years: Optional[float] = None,
        cv_embedding: Optional[List[float]] = None,
        weights: Optional[Dict[str, float]] = None,
        threshold: int = DEFAULT_MATCH_THRESHOLD,
    ) -> Optional[IndustryMatchResult]:
        target = self.resolve_industry(industry_query)
        if target is None:
            return None
        all_results = self.evaluate_cv_industries(
            raw_text=raw_text,
            summary=summary,
            parsed_skills=parsed_skills,
            parsed_titles=parsed_titles,
            parsed_years=parsed_years,
            cv_embedding=cv_embedding,
            weights=weights,
            threshold=threshold,
        )
        for r in all_results:
            if r.industry_id == target.id:
                return r
        return None

    @staticmethod
    def _build_reason(
        industry_name: str,
        overall: int,
        matched_titles: List[str],
        matched_skills: List[str],
        years: Optional[float],
        matched_context: List[str],
        threshold: int,
    ) -> str:
        if overall < threshold:
            return f"Chưa đủ tín hiệu chuyên môn thuộc ngành {industry_name}."
        parts: List[str] = []
        if matched_titles:
            parts.append(f"Chức danh phù hợp: {', '.join(matched_titles[:3])}")
        if matched_skills:
            parts.append(f"Kỹ năng chuyên môn: {', '.join(matched_skills[:5])}")
        if years is not None and years > 0:
            parts.append(f"Kinh nghiệm {years} năm")
        if not parts and matched_context:
            parts.append(f"Ngữ cảnh phù hợp: {', '.join(matched_context[:3])}")
        if not parts:
            parts.append(f"Ngữ nghĩa CV tương đồng với lĩnh vực {industry_name}")
        return " | ".join(parts)
