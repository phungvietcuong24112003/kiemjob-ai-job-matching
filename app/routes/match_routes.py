from typing import List
from fastapi import APIRouter, Depends
from app.core.config import settings
from app.core.security import verify_internal_secret
from app.schemas.match_schema import (
    IndustryClassifyRequest,
    IndustryClassifyResponse,
    IndustryInfo,
    IndustryScoreItem,
    IndustrySearchRequest,
    IndustrySearchResponse,
    IndustrySearchResultItem,
    MatchRequest,
    MatchResponse,
    QueryParseRequest,
    QueryParseResponse,
)
from app.services.industry_matcher import IndustryMatcher
from app.services.query_parser import QueryParser
from app.services.scoring_engine import ScoringEngine

router = APIRouter(prefix=settings.API_V1_STR, tags=["CV-Job Matching"])

_scoring_engine = ScoringEngine()
_industry_matcher = IndustryMatcher()
_query_parser = QueryParser(
    industry_matcher=_industry_matcher,
    skill_extractor=_scoring_engine.skill_extractor,
)


@router.post("/match", response_model=MatchResponse, dependencies=[Depends(verify_internal_secret)])
def match_cv_and_job(request: MatchRequest) -> MatchResponse:
    """
    Phân tích và chấm điểm mức độ phù hợp giữa 1 CV và 1 Job Description
    bằng thuật toán NLP truyền thống (Taxonomy + RapidFuzz + TF-IDF Cosine + Evidence Verification).
    """
    return _scoring_engine.evaluate(request)


@router.get("/industries", response_model=List[IndustryInfo])
def list_supported_industries() -> List[IndustryInfo]:
    """Trả về danh sách toàn bộ ngành nghề được hỗ trợ và các tên gọi đồng nghĩa."""
    return [
        IndustryInfo(id=ind.id, name=ind.name, aliases=ind.aliases)
        for ind in _industry_matcher.industries
    ]


@router.post(
    "/cv/classify-industry",
    response_model=IndustryClassifyResponse,
    dependencies=[Depends(verify_internal_secret)],
)
def classify_cv_industry(request: IndustryClassifyRequest) -> IndustryClassifyResponse:
    """
    Phân loại ngành nghề cho 1 CV và tính vector embedding 1 lần để lưu trữ vào DB.
    """
    pp = request.parsed_profile
    skills = pp.skills if pp else []
    titles = pp.job_titles if pp else []
    years = pp.years_experience if pp else None
    summary = request.summary or (pp.summary if pp else None)

    evaluated = _industry_matcher.evaluate_cv_industries(
        raw_text=request.raw_text,
        summary=summary,
        parsed_skills=skills,
        parsed_titles=titles,
        parsed_years=years,
    )
    matched = [r for r in evaluated if r.is_match]
    top_items = (matched if matched else evaluated)[: request.top_k]

    embedding = (
        _industry_matcher.compute_cv_embedding(
            raw_text=request.raw_text,
            summary=summary,
            parsed_skills=skills,
            parsed_titles=titles,
        )
        if request.include_embedding
        else None
    )

    return IndustryClassifyResponse(
        cv_id=request.cv_id,
        primary_industry=matched[0].industry_name if matched else None,
        industries=[
            IndustryScoreItem(
                industry_id=r.industry_id,
                industry_name=r.industry_name,
                overall_score=r.overall_score,
                semantic_score=r.semantic_score,
                skill_score=r.skill_score,
                title_score=r.title_score,
                experience_context_score=r.experience_context_score,
                matched_skills=r.matched_skills,
                matched_titles=r.matched_titles,
                match_level=r.match_level,
                reason=r.reason,
                is_match=r.is_match,
            )
            for r in top_items
        ],
        embedding=embedding,
    )


@router.post(
    "/cv/search-by-industry",
    response_model=IndustrySearchResponse,
    dependencies=[Depends(verify_internal_secret)],
)
def search_cvs_by_industry(request: IndustrySearchRequest) -> IndustrySearchResponse:
    """
    Chấm điểm, lọc và xếp hạng danh sách CV theo ngành nghề bằng thuật toán đa tín hiệu
    (Semantic + Skill + Job Title + Experience/Context).
    """
    resolved = _industry_matcher.resolve_industry(request.industry)
    if resolved is None:
        return IndustrySearchResponse(
            industry=request.industry,
            resolved_industry=None,
            threshold=request.threshold,
            total_evaluated=len(request.candidates),
            total_matched=0,
            results=[],
        )

    matched_results: List[IndustrySearchResultItem] = []
    for cand in request.candidates:
        pp = cand.parsed_profile
        res = _industry_matcher.match_single_industry(
            industry_query=request.industry,
            raw_text=cand.raw_text,
            summary=cand.summary or (pp.summary if pp else None),
            parsed_skills=pp.skills if pp else [],
            parsed_titles=pp.job_titles if pp else [],
            parsed_years=pp.years_experience if pp else None,
            cv_embedding=cand.embedding,
            threshold=request.threshold,
        )
        if res and res.is_match:
            matched_results.append(
                IndustrySearchResultItem(
                    cv_id=cand.cv_id,
                    industry_id=res.industry_id,
                    industry_name=res.industry_name,
                    overall_score=res.overall_score,
                    semantic_score=res.semantic_score,
                    skill_score=res.skill_score,
                    title_score=res.title_score,
                    experience_context_score=res.experience_context_score,
                    matched_skills=res.matched_skills,
                    matched_titles=res.matched_titles,
                    match_level=res.match_level,
                    reason=res.reason,
                )
            )

    matched_results.sort(
        key=lambda x: (x.overall_score, x.skill_score, x.title_score), reverse=True
    )
    return IndustrySearchResponse(
        industry=request.industry,
        resolved_industry=resolved.name,
        threshold=request.threshold,
        total_evaluated=len(request.candidates),
        total_matched=len(matched_results),
        results=matched_results,
    )


@router.post(
    "/search/parse-query",
    response_model=QueryParseResponse,
    dependencies=[Depends(verify_internal_secret)],
)
def parse_search_query(request: QueryParseRequest) -> QueryParseResponse:
    """
    Phân tích câu chat tìm kiếm ứng viên bằng ngôn ngữ tự nhiên thành JSON tiêu chí có cấu trúc.
    """
    return _query_parser.parse(request.query)
