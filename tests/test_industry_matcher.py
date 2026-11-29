from fastapi.testclient import TestClient
from app.core.config import settings
from app.main import app
from app.services.industry_matcher import IndustryMatcher

client = TestClient(app)
HEADERS = {"X-Internal-Secret": settings.INTERNAL_SECRET_KEY}
matcher = IndustryMatcher()

PHUNG_VIET_CUONG_SUMMARY = (
    "Phùng Việt Cường là Developer với khoảng 4.0 năm kinh nghiệm thực tế. "
    "Có năng lực chuyên môn tập trung vào: css, express, html, java, mysql. "
    "Học vấn đạt trình độ Đại học."
)


def test_phung_viet_cuong_cv_matches_it():
    res = matcher.match_single_industry(
        industry_query="Công nghệ thông tin",
        raw_text=PHUNG_VIET_CUONG_SUMMARY,
        summary=PHUNG_VIET_CUONG_SUMMARY,
    )
    assert res is not None
    assert res.is_match is True
    assert res.overall_score >= 60
    assert "developer" in res.matched_titles
    for expected_skill in ("java", "express", "html", "css", "mysql"):
        assert expected_skill in res.matched_skills


def test_required_multi_industry_matrix():
    cases = [
        (
            "Developer 4 năm, Java, CSS, Express, HTML, MySQL",
            "Công nghệ thông tin",
            35,
        ),
        (
            "Backend Developer, Spring Boot, PostgreSQL, Docker, Microservices, REST API",
            "Công nghệ thông tin",
            65,
        ),
        (
            "Digital Marketing Executive, SEO, Google Ads, Facebook Ads, Content Marketing",
            "Marketing",
            65,
        ),
        (
            "Sales Executive, tư vấn khách hàng, đàm phán hợp đồng, B2B, chăm sóc khách hàng",
            "Kinh doanh",
            65,
        ),
        (
            "Kế toán tổng hợp, báo cáo tài chính, MISA, kê khai thuế GTGT",
            "Tài chính - Kế toán",
            65,
        ),
        (
            "Graphic Designer, Photoshop, Illustrator, Figma, thiết kế bộ nhận diện thương hiệu",
            "Thiết kế - Đồ họa",
            65,
        ),
        (
            "Nhân viên tuyển dụng, C&B, HRM, tính lương, BHXH, sàng lọc hồ sơ",
            "Nhân sự",
            65,
        ),
        (
            "Giáo viên tiếng Anh, giảng dạy, soạn giáo án, luyện thi IELTS",
            "Giáo dục - Đào tạo",
            65,
        ),
        (
            "Nhân viên Logistics, xuất nhập khẩu, khai báo hải quan, chứng từ, Incoterms",
            "Logistics - Xuất nhập khẩu",
            65,
        ),
        (
            "Nhân viên hành chính văn phòng, văn thư lưu trữ, lễ tân, soạn thảo văn bản",
            "Hành chính - Văn phòng",
            55,
        ),
        (
            "Kỹ sư xây dựng, giám sát thi công, bóc tách khối lượng, AutoCAD, Revit",
            "Xây dựng",
            60,
        ),
        (
            "Dược sĩ nhà thuốc, tư vấn sử dụng thuốc, GPP, dược lâm sàng",
            "Y tế - Dược",
            60,
        ),
        (
            "Quản lý nhà hàng khách sạn F&B, nghiệp vụ lễ tân, đặt phòng Opera PMS",
            "Du lịch - Nhà hàng - Khách sạn",
            60,
        ),
        (
            "Kỹ sư sản xuất nhà máy, quản lý chất lượng ISO 9001, Lean, 5S, Kaizen",
            "Sản xuất - Vận hành",
            60,
        ),
        (
            "Chuyên viên pháp chế doanh nghiệp, soạn thảo hợp đồng, tư vấn luật thương mại",
            "Luật - Pháp lý",
            60,
        ),
    ]

    for cv_text, industry, min_score in cases:
        res = matcher.match_single_industry(industry_query=industry, raw_text=cv_text)
        assert res is not None, f"Industry '{industry}' not resolved"
        assert res.is_match is True, f"Expected match for '{cv_text}' -> '{industry}', got {res}"
        assert res.overall_score >= min_score, (
            f"Score too low for '{cv_text}' -> '{industry}': {res.overall_score} < {min_score}"
        )


def test_unrelated_cv_rejected():
    res = matcher.match_single_industry(
        industry_query="Công nghệ thông tin",
        raw_text="Kế toán tổng hợp 5 năm kinh nghiệm, lập báo cáo tài chính, sử dụng phần mềm MISA, kê khai thuế.",
    )
    assert res is not None
    assert res.is_match is False
    assert res.overall_score < 35


def test_cross_industry_noise_control():
    # Kế toán có nhắc 1 từ khóa kỹ thuật đơn lẻ (SQL) nhưng domain chính là Tài chính - Kế toán
    cv = (
        "Kế toán trưởng 6 năm kinh nghiệm lập báo cáo tài chính, kiểm toán nội bộ, "
        "quyết toán thuế, sử dụng MISA, SAP, có biết SQL cơ bản để xuất dữ liệu."
    )
    it_res = matcher.match_single_industry("Công nghệ thông tin", raw_text=cv)
    acc_res = matcher.match_single_industry("Tài chính - Kế toán", raw_text=cv)
    assert acc_res is not None and acc_res.is_match is True and acc_res.overall_score >= 65
    assert it_res is not None and it_res.overall_score < acc_res.overall_score
    assert it_res.is_match is False


def test_generic_skills_alone_do_not_match_it():
    res = matcher.match_single_industry(
        industry_query="Công nghệ thông tin",
        raw_text="Kỹ năng giao tiếp tốt, làm việc nhóm, thành thạo Word, Excel, PowerPoint, tiếng Anh giao tiếp.",
    )
    assert res is not None
    assert res.is_match is False


def test_title_only_and_skills_only_cases():
    title_only = matcher.match_single_industry("Công nghệ thông tin", raw_text="Backend Developer với 2 năm kinh nghiệm.")
    assert title_only is not None and title_only.is_match is True

    skills_only = matcher.match_single_industry(
        "Công nghệ thông tin",
        raw_text="Thành thạo Java, Spring Boot, PostgreSQL, Docker, REST API.",
    )
    assert skills_only is not None and skills_only.is_match is True


def test_english_vietnamese_casing_and_diacritics_invariance():
    en_res = matcher.match_single_industry(
        "Công nghệ thông tin",
        raw_text="Senior Software Engineer with 5 years of experience in Python, FastAPI, Docker, AWS.",
    )
    assert en_res is not None and en_res.is_match is True and en_res.overall_score >= 65

    no_diacritic_upper = matcher.match_single_industry(
        "Tài chính - Kế toán",
        raw_text="KE TOAN TONG HOP 3 NAM KINH NGHIEM, LAP BAO CAO TAI CHINH, PHAN MEM MISA.",
    )
    assert no_diacritic_upper is not None and no_diacritic_upper.is_match is True and no_diacritic_upper.overall_score >= 55


def test_api_endpoints_industries_classify_and_search_with_precomputed_embedding():
    r_ind = client.get("/api/v1/industries")
    assert r_ind.status_code == 200
    assert len(r_ind.json()) >= 14

    r_cls = client.post(
        "/api/v1/cv/classify-industry",
        headers=HEADERS,
        json={
            "cv_id": 101,
            "raw_text": PHUNG_VIET_CUONG_SUMMARY,
            "summary": PHUNG_VIET_CUONG_SUMMARY,
            "include_embedding": True,
        },
    )
    assert r_cls.status_code == 200
    cls_data = r_cls.json()
    assert cls_data["primary_industry"] == "Công nghệ thông tin"
    assert isinstance(cls_data["embedding"], list) and len(cls_data["embedding"]) > 0

    r_search = client.post(
        "/api/v1/cv/search-by-industry",
        headers=HEADERS,
        json={
            "industry": "Công nghệ thông tin",
            "threshold": 35,
            "candidates": [
                {
                    "cv_id": 101,
                    "raw_text": PHUNG_VIET_CUONG_SUMMARY,
                    "summary": PHUNG_VIET_CUONG_SUMMARY,
                    "embedding": cls_data["embedding"],
                },
                {
                    "cv_id": 102,
                    "raw_text": "Kế toán tổng hợp, báo cáo tài chính, MISA",
                    "summary": "Kế toán tổng hợp, báo cáo tài chính, MISA",
                },
            ],
        },
    )
    assert r_search.status_code == 200
    search_data = r_search.json()
    assert search_data["resolved_industry"] == "Công nghệ thông tin"
    assert search_data["total_matched"] == 1
    assert search_data["results"][0]["cv_id"] == 101
    assert search_data["results"][0]["overall_score"] >= 60
