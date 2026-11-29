import re
from typing import Dict, List, Optional, Set, Tuple

from rapidfuzz import fuzz

from app.schemas.match_schema import QueryParseResponse, SkillGroup
from app.services.industry_matcher import (
    IndustryMatcher,
    normalize_for_match,
    strip_accents,
)
from app.services.skill_extractor import SkillExtractor
from app.services.text_processor import TextProcessor


_PROVINCES: List[Tuple[str, List[str]]] = [
    ("Hà Nội", ["hà nội", "ha noi", "tp hà nội", "tp. hà nội", "hn"]),
    ("Hồ Chí Minh", ["hồ chí minh", "ho chi minh", "tp.hcm", "tp hcm", "tphcm", "hcm", "sài gòn", "sai gon"]),
    ("Đà Nẵng", ["đà nẵng", "da nang", "tp đà nẵng"]),
    ("Hải Phòng", ["hải phòng", "hai phong"]),
    ("Cần Thơ", ["cần thơ", "can tho"]),
    ("Bình Dương", ["bình dương", "binh duong"]),
    ("Đồng Nai", ["đồng nai", "dong nai"]),
    ("Bà Rịa - Vũng Tàu", ["bà rịa - vũng tàu", "vũng tàu", "vung tau"]),
    ("Bắc Ninh", ["bắc ninh", "bac ninh"]),
    ("Hải Dương", ["hải dương", "hai duong"]),
    ("Hưng Yên", ["hưng yên", "hung yen"]),
    ("Quảng Ninh", ["quảng ninh", "quang ninh"]),
    ("Thái Nguyên", ["thái nguyên", "thai nguyen"]),
    ("Vĩnh Phúc", ["vĩnh phúc", "vinh phuc"]),
    ("Thanh Hóa", ["thanh hóa", "thanh hoa"]),
    ("Nghệ An", ["nghệ an", "nghe an"]),
    ("Thừa Thiên Huế", ["thừa thiên huế", "huế", "hue"]),
    ("Khánh Hòa", ["khánh hòa", "nha trang"]),
    ("Lâm Đồng", ["lâm đồng", "đà lạt", "da lat"]),
    ("Long An", ["long an"]),
    ("Bắc Giang", ["bắc giang", "bac giang"]),
]

_PREFERRED_SPLIT_RE = re.compile(
    r"(?i)(?:,|;|\.|^|\s)\s*(?=(?:ưu\s*tiên|uu\s*tien|lợi\s*thế|loi\s*the|"
    r"điểm\s*cộng|diem\s*cong|cộng\s*điểm|cong\s*diem|nếu\s*có|neu\s*co|"
    r"preferred|nice\s*to\s*have|bonus|plus)\b)"
)

_PREFERRED_PREFIX_RE = re.compile(
    r"(?i)^(?:ưu\s*tiên|uu\s*tien|lợi\s*thế|loi\s*the|điểm\s*cộng|diem\s*cong|"
    r"cộng\s*điểm|cong\s*diem|nếu\s*có|neu\s*co|preferred|nice\s*to\s*have|bonus|plus)\s*:?\s*"
)

_WORK_LOC_CUE_RE = re.compile(
    r"(?i)\b(làm\s*việc\s*(?:tại|ở)|lam\s*viec\s*(?:tai|o)|nơi\s*làm\s*việc|"
    r"noi\s*lam\s*viec|đi\s*làm\s*(?:tại|ở)|công\s*tác\s*(?:tại|ở)|"
    r"work\s*(?:in|at)|based\s*in)\s*$"
)
_CANDIDATE_LOC_CUE_RE = re.compile(
    r"(?i)\b(ứng\s*viên\s*(?:tại|ở)|ung\s*vien\s*(?:tai|o)|đang\s*ở|dang\s*o|"
    r"sinh\s*sống\s*(?:tại|ở)|sinh\s*song\s*(?:tai|o)|cư\s*trú\s*(?:tại|ở)|"
    r"người\s*(?:ở|tại)|ở|tại|khu\s*vực|o|tai|khu\s*vuc)\s*$"
)

_NODE_CONTEXT_HINTS = (
    "node.js", "nodejs", "express", "javascript", "typescript", "react", "vue",
    "angular", "backend", "fullstack", "mongodb", "rest api", "api", "npm", "nest"
)

_TECH_SLASH_TOKENS = {"ci/cd", "ui/ux", "qa/qc", "b2b/b2c", "c/c++"}

_ROLE_EQUIVALENT_MAP: List[Tuple[List[str], str]] = [
    (["backend developer", "backend engineer", "lập trình viên backend", "lap trinh vien backend", "làm backend", "lam backend", "backend"], "Backend Developer"),
    (["frontend developer", "frontend engineer", "lập trình viên frontend", "lap trinh vien frontend", "làm frontend", "lam frontend", "frontend"], "Frontend Developer"),
    (["fullstack developer", "full-stack developer", "fullstack engineer", "lập trình viên fullstack", "fullstack"], "Fullstack Developer"),
    (["java developer", "lập trình viên java", "lap trinh vien java"], "Java Developer"),
    (["python developer", "lập trình viên python", "lap trinh vien python"], "Python Developer"),
    (["devops engineer", "devops", "sre"], "DevOps Engineer"),
    (["data analyst", "phân tích dữ liệu", "phan tich du lieu"], "Data Analyst"),
    (["data engineer", "kỹ sư dữ liệu", "ky su du lieu"], "Data Engineer"),
    (["ai engineer", "machine learning engineer", "kỹ sư ai"], "AI Engineer"),
    (["tester", "qa engineer", "qc engineer", "qa/qc", "kiểm thử phần mềm", "kiem thu phan mem"], "Tester / QA"),
    (["system administrator", "sysadmin", "quản trị hệ thống", "quan tri he thong"], "System Administrator"),
    (["lập trình viên", "lap trinh vien", "developer", "software engineer", "kỹ sư phần mềm"], "Software Developer"),
    (["kế toán tổng hợp", "ke toan tong hop", "kế toán", "ke toan", "accountant"], "Kế toán"),
    (["digital marketing", "marketing", "tiếp thị", "tiep thi", "marcom"], "Marketing"),
    (["nhân sự", "nhan su", "hr", "human resources", "tuyển dụng", "tuyen dung"], "Nhân sự"),
    (["thiết kế đồ họa", "thiet ke do hoa", "graphic designer", "đồ họa", "do hoa"], "Graphic Designer"),
    (["kinh doanh", "bán hàng", "ban hang", "sales", "business development"], "Kinh doanh / Sales"),
]

_STOP_SKILL_PHRASES = {
    "kinh nghiệm", "kinh nghiem", "làm việc", "lam viec", "làm về", "lam ve",
    "ứng viên", "ung vien", "người", "nguoi", "nhân viên", "nhan vien",
    "lập trình", "lap trinh", "biết", "biet", "thành thạo", "thanh thao",
    "sử dụng", "su dung", "có khả năng", "co kha nang", "tìm", "tim",
    "cần", "can", "muốn", "muon", "giúp tôi", "giup toi", "bắt buộc", "bat buoc",
    "ưu tiên", "uu tien", "năm", "nam", "ở", "o", "tại", "tai",
    "người giúp tôi", "nguoi giup toi", "giúp", "giup", "tôi", "toi",
    "vài người", "vai nguoi", "một số", "mot so", "ai đó", "ai do",
}

_GENERIC_ROLE_WORDS = {
    "người", "nguoi", "giúp", "giup", "tôi", "toi", "bạn", "ban", "mình", "minh",
    "ứng", "ung", "viên", "vien", "nhân", "nhan", "vài", "vai", "một", "mot",
    "số", "so", "nào", "nao", "đó", "do", "gì", "gi", "cần", "can", "tìm", "tim",
}


class QueryParser:
    """
    Phân tích câu chat tìm kiếm ứng viên bằng ngôn ngữ tự nhiên thành JSON có cấu trúc.
    Hỗ trợ: đa kỹ năng, quan hệ AND/OR, required vs preferred, tiếng Việt có/không dấu & tiếng Anh,
    chức danh ngoài 14 ngành taxonomy, phân biệt candidate_location vs work_location.
    """

    def __init__(
        self,
        industry_matcher: Optional[IndustryMatcher] = None,
        skill_extractor: Optional[SkillExtractor] = None,
    ):
        self.industry_matcher = industry_matcher or IndustryMatcher()
        self.skill_extractor = skill_extractor or SkillExtractor()

    def parse(self, raw_query: str) -> QueryParseResponse:
        cleaned = TextProcessor.clean_text(raw_query or "", max_chars=1000).strip()
        if not cleaned or len(cleaned) < 3:
            return QueryParseResponse(
                intent="CLARIFY_NEEDED",
                needs_clarification=True,
                clarification_message="Vui lòng nhập yêu cầu tìm kiếm cụ thể hơn (ví dụ: vị trí, kỹ năng hoặc kinh nghiệm cần tìm).",
                confidence=0.0,
            )

        # 1. Tách phần điều kiện bắt buộc (required) và ưu tiên (preferred)
        req_text, pref_texts = self._split_required_and_preferred(cleaned)

        # 2. Trích xuất địa điểm trước để tránh nhầm tên tỉnh thành thành kỹ năng
        cand_loc, work_loc, amb_loc, loc_spans = self._extract_locations(cleaned)
        req_without_loc = self._remove_spans(req_text, loc_spans)

        # 3. Trích xuất số năm kinh nghiệm, học vấn, số lượng yêu cầu
        min_years = self._extract_min_years(cleaned)
        edu_level = self._extract_education(cleaned)
        req_count = self._extract_requested_count(cleaned)

        # 4. Trích xuất kỹ năng & nhóm AND/OR trong phần required + kỹ năng trong preferred
        required_skill_groups = self._extract_skill_groups(req_without_loc, cleaned)
        preferred_skills = self._extract_flat_skills(" ".join(pref_texts), cleaned) if pref_texts else []

        # Loại trùng nếu một kỹ năng đã nằm ở required
        req_skill_set = {s for g in required_skill_groups for s in g.skills}
        preferred_skills = [s for s in preferred_skills if s not in req_skill_set]

        # 5. Nhận diện chức danh, cụm nghề nghiệp tự do và ngành nghề (không giới hạn 14 ngành)
        job_title, role_phrases = self._extract_roles(req_without_loc, req_skill_set)
        industry = self._infer_industry(cleaned, job_title, req_skill_set)

        # 6. Xây dựng mô tả điều kiện bắt buộc / ưu tiên
        required_conditions: List[str] = []
        if job_title:
            required_conditions.append(job_title)
        for grp in required_skill_groups:
            if grp.operator == "OR" and len(grp.skills) > 1:
                required_conditions.append(" OR ".join(grp.skills))
            else:
                required_conditions.extend(grp.skills)
        if min_years is not None:
            required_conditions.append(f">= {min_years} năm kinh nghiệm")
        if cand_loc:
            required_conditions.append(f"Ứng viên tại {cand_loc}")

        preferred_conditions: List[str] = [p.strip() for p in pref_texts if p.strip()]

        # 7. Kiểm tra tính mơ hồ
        has_any_signal = bool(
            industry
            or job_title
            or role_phrases
            or required_skill_groups
            or preferred_skills
            or min_years is not None
            or edu_level
            or cand_loc
            or work_loc
        )

        if not has_any_signal:
            return QueryParseResponse(
                intent="CLARIFY_NEEDED",
                needs_clarification=True,
                clarification_message=(
                    "Yêu cầu hiện tại chưa đủ rõ để tìm ứng viên. "
                    "Vui lòng nêu rõ vị trí công việc, kỹ năng chuyên môn hoặc lĩnh vực bạn cần tìm."
                ),
                confidence=0.1,
            )

        if amb_loc and not cand_loc and not work_loc:
            return QueryParseResponse(
                intent="CLARIFY_NEEDED",
                industry=industry,
                job_title=job_title,
                extracted_role_phrases=role_phrases,
                required_skill_groups=required_skill_groups,
                preferred_skills=preferred_skills,
                location=amb_loc,
                min_years=min_years,
                education_level=edu_level,
                requested_count=req_count,
                required_conditions=required_conditions,
                preferred_conditions=preferred_conditions,
                needs_clarification=True,
                clarification_message=(
                    f"Bạn muốn tìm ứng viên đang sinh sống tại {amb_loc} hay chỉ làm việc tại {amb_loc}? "
                    "Vui lòng nói rõ (VD: 'ứng viên ở Hà Nội')."
                ),
                confidence=0.4,
            )

        confidence = 0.85 if (job_title or required_skill_groups) else 0.65
        if industry and (job_title or required_skill_groups):
            confidence = 0.92

        return QueryParseResponse(
            intent="SEARCH_CANDIDATES",
            industry=industry,
            job_title=job_title,
            extracted_role_phrases=role_phrases,
            required_skill_groups=required_skill_groups,
            preferred_skills=preferred_skills,
            candidate_location=cand_loc,
            work_location=work_loc,
            location=None,
            min_years=min_years,
            education_level=edu_level,
            requested_count=req_count,
            required_conditions=required_conditions,
            preferred_conditions=preferred_conditions,
            needs_clarification=False,
            clarification_message=None,
            confidence=confidence,
        )

    @staticmethod
    def _split_required_and_preferred(text: str) -> Tuple[str, List[str]]:
        parts = _PREFERRED_SPLIT_RE.split(text)
        req_parts: List[str] = []
        pref_parts: List[str] = []
        for p in parts:
            stripped = p.strip(" ,.;")
            if not stripped:
                continue
            if _PREFERRED_PREFIX_RE.match(stripped):
                clean_pref = _PREFERRED_PREFIX_RE.sub("", stripped).strip(" ,.;")
                if clean_pref:
                    pref_parts.append(clean_pref)
            else:
                req_parts.append(stripped)
        return ", ".join(req_parts), pref_parts

    @staticmethod
    def _extract_locations(text: str) -> Tuple[Optional[str], Optional[str], Optional[str], List[Tuple[int, int]]]:
        norm = normalize_for_match(text)
        folded = strip_accents(norm)
        cand_loc: Optional[str] = None
        work_loc: Optional[str] = None
        amb_loc: Optional[str] = None
        spans: List[Tuple[int, int]] = []

        for canonical, aliases in _PROVINCES:
            for alias in sorted(aliases, key=len, reverse=True):
                alias_fold = strip_accents(alias)
                pat = re.compile(rf"(?<![a-z0-9]){re.escape(alias_fold)}(?![a-z0-9])", re.IGNORECASE)
                m = pat.search(folded)
                if not m:
                    continue
                prefix = folded[max(0, m.start() - 35) : m.start()]
                spans.append((m.start(), m.end()))
                if _WORK_LOC_CUE_RE.search(prefix):
                    work_loc = work_loc or canonical
                elif _CANDIDATE_LOC_CUE_RE.search(prefix):
                    cand_loc = cand_loc or canonical
                else:
                    amb_loc = amb_loc or canonical
                break

        if cand_loc and work_loc:
            amb_loc = None
        elif cand_loc or work_loc:
            amb_loc = None
        return cand_loc, work_loc, amb_loc, spans

    @staticmethod
    def _remove_spans(text: str, spans: List[Tuple[int, int]]) -> str:
        # Không cắt index trực tiếp trên bản đã clean nếu lệch độ dài, chỉ bỏ tên tỉnh/giới từ địa điểm bằng regex
        out = text
        for _, aliases in _PROVINCES:
            for alias in sorted(aliases, key=len, reverse=True):
                out = re.sub(
                    rf"(?i)(?:\b(?:ở|tại|đang\s*ở|sinh\s*sống\s*(?:tại|ở)|làm\s*việc\s*(?:tại|ở)|o|tai)\s+)?(?<![a-z0-9à-ỹ]){re.escape(alias)}(?![a-z0-9à-ỹ])",
                    " ",
                    out,
                )
        return re.sub(r"\s+", " ", out).strip()

    @staticmethod
    def _extract_min_years(text: str) -> Optional[float]:
        m = re.search(
            r"(?i)(?:tối\s*thiểu|toi\s*thieu|ít\s*nhất|it\s*nhat|trên|tren|từ|tu|hơn|hon|có|co)?\s*(\d+(?:[.,]\d+)?)\s*\+?\s*(?:năm|nam|years?|yrs?)",
            text,
        )
        if not m:
            return None
        try:
            val = float(m.group(1).replace(",", "."))
            return val if 0.0 < val <= 40.0 else None
        except ValueError:
            return None

    @staticmethod
    def _extract_education(text: str) -> Optional[str]:
        folded = strip_accents(normalize_for_match(text))
        if re.search(r"\b(tien si|phd|doctorate)\b", folded):
            return "tien_si"
        if re.search(r"\b(thac si|master)\b", folded):
            return "thac_si"
        if re.search(r"\b(dai hoc|cu nhan|ky su|bachelor)\b", folded):
            return "dai_hoc"
        if re.search(r"\b(cao dang|college)\b", folded):
            return "cao_dang"
        return None

    @staticmethod
    def _extract_requested_count(text: str) -> Optional[int]:
        # Chỉ nhận số lượng trước danh từ chỉ người/vị trí, không nhầm với số năm kinh nghiệm
        m = re.search(
            r"(?i)(?:tìm|tim|cần|can|tuyển|tuyen|muốn|muon)\s+(?:khoảng|khoang|tầm|tam)?\s*(\d{1,2})\s+(?!năm\b|nam\b|year|tháng|thang)",
            text,
        )
        if not m:
            return None
        try:
            n = int(m.group(1))
            return n if 1 <= n <= 50 else None
        except ValueError:
            return None

    def _normalize_skill_token(self, raw_token: str, full_context: str) -> str:
        norm = normalize_for_match(raw_token)
        if not norm:
            return ""
        folded_ctx = strip_accents(normalize_for_match(full_context))

        # Quy tắc chuẩn hóa nghiêm ngặt theo thiết kế:
        # 1. 'spring' KHÔNG tự động thành 'spring boot'
        if norm in ("spring", "spring framework"):
            return "spring"
        if norm in ("springboot", "spring-boot", "spring boot"):
            return "spring boot"

        # 2. 'node' chỉ thành 'node.js' khi có ngữ cảnh JS/web/backend
        if norm == "node":
            if any(h in folded_ctx for h in _NODE_CONTEXT_HINTS):
                return "node.js"
            return "node"

        # 3. 'postgre' / 'postgres' -> 'postgresql'
        if norm in ("postgre", "postgres", "postgre sql", "postgresql"):
            return "postgresql"

        # 4. 'express.js' / 'expressjs' -> 'express'
        if norm in ("express", "express.js", "expressjs"):
            return "express"

        # 5. Tra SkillExtractor (giữ fuzzy >= 88 cho >= 5 ký tự)
        return self.skill_extractor.normalize_skill(norm)

    def _extract_flat_skills(self, segment: str, full_context: str) -> List[str]:
        if not segment or not segment.strip():
            return []
        found: List[str] = []
        seen: Set[str] = set()

        # 1. Từ điển SkillExtractor (có dấu & không dấu)
        for text_variant in (segment, strip_accents(segment)):
            for sk in self.skill_extractor.extract_skills_from_text(text_variant):
                norm = self._normalize_skill_token(sk.name, full_context)
                if norm and norm not in seen:
                    seen.add(norm)
                    found.append(norm)

        # Kiểm tra riêng 'spring' độc lập (không bị spring boot nuốt)
        if re.search(r"(?i)(?<![a-z0-9])spring(?![a-z0-9]|\s+boot\b|\s+mvc\b|\s+security\b)", segment):
            if "spring" not in seen and "spring boot" not in seen:
                seen.add("spring")
                found.append("spring")

        # 2. Bắt thêm kỹ năng/công nghệ ngoài dictionary từ cụm liệt kê kỹ thuật
        # VD: token tiếng Anh/ký tự công nghệ (Terraform, GraphQL, Airflow, Elasticsearch, ...)
        for m in re.finditer(r"(?<![a-z0-9à-ỹ+#.])([A-Za-z][A-Za-z0-9+#.\-/]{1,28})(?![a-z0-9à-ỹ+#.])", segment):
            tok = m.group(1)
            low = tok.lower()
            if low in _STOP_SKILL_PHRASES or len(low) < 2:
                continue
            # Bỏ qua từ thông thường tiếng Anh không phải tên công nghệ nếu chưa rõ,
            # chỉ nhận token có dấu hiệu công nghệ (viết hoa đầu/tất cả, chứa số/chấm/+/##/-)
            is_tech_shape = (
                tok[0].isupper()
                or any(ch in tok for ch in (".", "+", "#", "/"))
                or any(ch.isdigit() for ch in tok)
            )
            if not is_tech_shape:
                continue
            norm = self._normalize_skill_token(low, full_context)
            if norm in (
                "developer", "engineer", "backend", "frontend", "fullstack", "devops",
                "marketing", "sales", "tester", "qa", "hr", "manager", "executive",
                "senior", "junior", "fresher", "intern", "and", "or", "with", "java",
            ):
                if norm == "java" and norm not in seen:
                    seen.add("java")
                    found.append("java")
                continue
            if norm and norm not in seen:
                # Tránh thêm từ tiếng Việt không dấu bị tách
                if norm in ("tim", "can", "nguoi", "biet", "lam", "viec", "tai", "nam"):
                    continue
                seen.add(norm)
                found.append(norm)

        return found

    def _extract_skill_groups(self, req_text: str, full_context: str) -> List[SkillGroup]:
        if not req_text or not req_text.strip():
            return []

        # Tách các mệnh đề AND cấp cao theo dấu phẩy, chấm phẩy, 'và', 'có kinh nghiệm', 'thành thạo'
        clauses = re.split(
            r"(?i)\s*(?:,|;|\bvà\b|\bva\b|\bcó\s*kinh\s*nghiệm(?:\s*làm\s*việc)?(?:\s*với)?\b|"
            r"\bco\s*kinh\s*nghiem\b|\bthành\s*thạo\b|\bthanh\s*thao\b|\bbắt\s*buộc\s*biết\b|\bbiết\b|\bbiet\b)\s*",
            req_text,
        )

        and_skills: List[str] = []
        and_seen: Set[str] = set()
        or_groups: List[SkillGroup] = []

        for clause in clauses:
            c = clause.strip()
            if not c:
                continue

            # Kiểm tra OR trong mệnh đề: 'hoặc', 'hay', hoặc '/' (không phải ci/cd, ui/ux, qa/qc)
            has_or_word = bool(re.search(r"(?i)\b(?:hoặc|hoac|hay|or)\b", c))
            slash_or = False
            if "/" in c and c.lower() not in _TECH_SLASH_TOKENS:
                slash_parts = [p.strip() for p in c.split("/") if p.strip()]
                if len(slash_parts) >= 2 and all(
                    self._extract_flat_skills(sp, full_context) for sp in slash_parts
                ):
                    slash_or = True

            if has_or_word or slash_or:
                sub_parts = re.split(r"(?i)\s*(?:\bhoặc\b|\bhoac\b|\bhay\b|\bor\b|/)\s*", c)
                or_candidates: List[str] = []
                for sp in sub_parts:
                    for sk in self._extract_flat_skills(sp, full_context):
                        if sk not in or_candidates:
                            or_candidates.append(sk)
                if len(or_candidates) >= 2:
                    or_groups.append(SkillGroup(operator="OR", skills=or_candidates))
                    continue

            for sk in self._extract_flat_skills(c, full_context):
                if sk not in and_seen:
                    and_seen.add(sk)
                    and_skills.append(sk)

        # Loại kỹ năng đã thuộc nhóm OR khỏi nhóm AND
        or_member_set = {s for g in or_groups for s in g.skills}
        and_skills = [s for s in and_skills if s not in or_member_set]

        groups: List[SkillGroup] = []
        if and_skills:
            groups.append(SkillGroup(operator="AND", skills=and_skills))
        groups.extend(or_groups)
        return groups

    def _extract_roles(self, req_text: str, req_skills: Set[str]) -> Tuple[Optional[str], List[str]]:
        norm = normalize_for_match(req_text)
        folded = strip_accents(norm)
        phrases: List[str] = []
        primary_title: Optional[str] = None

        for aliases, canonical in _ROLE_EQUIVALENT_MAP:
            for al in sorted(aliases, key=len, reverse=True):
                al_fold = strip_accents(al)
                if re.search(rf"(?<![a-z0-9]){re.escape(al_fold)}(?![a-z0-9])", folded):
                    if primary_title is None:
                        primary_title = canonical
                    if canonical not in phrases:
                        phrases.append(canonical)
                    break

        # Nếu chưa khớp map phổ biến, trích xuất cụm chức danh tự do sau động từ tuyển dụng (ngoài 14 ngành)
        if not primary_title:
            m = re.search(
                r"(?i)(?:tìm|tim|cần|can|tuyển|tuyen|làm\s*về|lam\s*ve|vị\s*trí|vi\s*tri)\s+"
                r"(?:khoảng\s*\d+\s*|\d+\s+|vài\s+|một\s*số\s+|nhân\s*viên\s+|chuyên\s*viên\s+|kỹ\s*sư\s+)?"
                r"([a-zà-ỹ0-9\s\-/]{3,45}?)(?=\s*(?:,|;|\bbiết\b|\bbiet\b|\bcó\b|\bco\b|\bưu\s*tiên\b|$))",
                req_text,
            )
            if m:
                candidate_phrase = m.group(1).strip(" ,.;")
                low_cp = normalize_for_match(candidate_phrase)
                cp_words = [w for w in low_cp.split() if w]
                has_meaningful_word = any(w not in _GENERIC_ROLE_WORDS for w in cp_words)
                if (
                    low_cp
                    and has_meaningful_word
                    and low_cp not in _STOP_SKILL_PHRASES
                    and low_cp not in req_skills
                    and len(cp_words) <= 5
                ):
                    primary_title = candidate_phrase
                    phrases.append(candidate_phrase)

        return primary_title, phrases

    def _infer_industry(self, query: str, job_title: Optional[str], req_skills: Set[str]) -> Optional[str]:
        results = self.industry_matcher.evaluate_cv_industries(
            raw_text=query,
            parsed_skills=list(req_skills),
            parsed_titles=[job_title] if job_title else [],
            threshold=45,
        )
        if results and results[0].is_match and results[0].overall_score >= 45:
            return results[0].industry_name
        return None
