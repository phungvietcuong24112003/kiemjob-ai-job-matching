from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

client = TestClient(app)
HEADERS = {"X-Internal-Secret": settings.INTERNAL_SECRET_KEY}


def _parse(query: str) -> dict:
    resp = client.post(
        "/api/v1/search/parse-query",
        headers=HEADERS,
        json={"query": query},
    )
    assert resp.status_code == 200
    return resp.json()


def test_parse_basic_queries():
    r1 = _parse("Tôi cần vài người làm về kế toán ở Hà Nội.")
    assert r1["intent"] == "SEARCH_CANDIDATES"
    assert r1["candidate_location"] == "Hà Nội"
    assert r1["work_location"] is None
    assert r1["job_title"] == "Kế toán"
    assert r1["requested_count"] is None

    r2 = _parse("Tìm giúp tôi một số ứng viên có khả năng làm Backend ở TP.HCM.")
    assert r2["job_title"] == "Backend Developer"
    assert r2["candidate_location"] == "Hồ Chí Minh"

    r3 = _parse("Tôi cần 5 Java Developer có ít nhất 2 năm kinh nghiệm.")
    assert r3["requested_count"] == 5
    assert r3["min_years"] == 2.0
    assert r3["candidate_location"] is None


def test_parse_multi_skills_and_abbreviations():
    r1 = _parse("Tìm Backend Developer biết Java, Spring Boot, Docker, MySQL và Redis.")
    and_skills = [s for g in r1["required_skill_groups"] if g["operator"] == "AND" for s in g["skills"]]
    for sk in ("java", "spring boot", "docker", "mysql", "redis"):
        assert sk in and_skills

    r2 = _parse("Tìm DevOps Engineer biết Docker, K8s, Linux, Jenkins, CI/CD và AWS.")
    and_skills_2 = [s for g in r2["required_skill_groups"] if g["operator"] == "AND" for s in g["skills"]]
    for sk in ("docker", "kubernetes", "linux", "jenkins", "ci/cd", "aws"):
        assert sk in and_skills_2

    # Postgre -> postgresql, JS -> javascript, Java != JavaScript
    r3 = _parse("Tìm người biết JS, Postgre và Java.")
    and_skills_3 = [s for g in r3["required_skill_groups"] if g["operator"] == "AND" for s in g["skills"]]
    assert "javascript" in and_skills_3
    assert "postgresql" in and_skills_3
    assert "java" in and_skills_3


def test_parse_and_or_and_required_vs_preferred():
    r1 = _parse("Tìm người biết Java hoặc Kotlin, có kinh nghiệm Docker, ưu tiên Kubernetes.")
    or_groups = [g for g in r1["required_skill_groups"] if g["operator"] == "OR"]
    and_groups = [g for g in r1["required_skill_groups"] if g["operator"] == "AND"]
    assert any(set(g["skills"]) == {"java", "kotlin"} for g in or_groups)
    assert any("docker" in g["skills"] for g in and_groups)
    assert "kubernetes" in r1["preferred_skills"]
    assert "kubernetes" not in [s for g in r1["required_skill_groups"] for s in g["skills"]]

    r2 = _parse("Tìm người biết Java, Docker hoặc Kubernetes, có kinh nghiệm MySQL hoặc PostgreSQL.")
    or_groups_2 = [g for g in r2["required_skill_groups"] if g["operator"] == "OR"]
    assert len(or_groups_2) == 2


def test_parse_spring_and_node_context_rules():
    # 'spring' không tự động thành 'spring boot'
    r_spring = _parse("Tìm lập trình viên biết Spring và Java")
    skills = [s for g in r_spring["required_skill_groups"] for s in g["skills"]]
    assert "spring" in skills
    assert "spring boot" not in skills

    # 'node' chỉ thành 'node.js' khi có ngữ cảnh web/backend/JS
    r_node = _parse("Tìm Backend Developer biết Node, Express và MongoDB")
    skills_node = [s for g in r_node["required_skill_groups"] for s in g["skills"]]
    assert "node.js" in skills_node


def test_parse_short_ambiguous_skills_c_and_go():
    # 'C' và 'Go' chỉ bắt khi có ngữ cảnh kỹ thuật
    r_go = _parse("Tìm Backend Developer biết Go, Docker và microservices")
    skills_go = [s for g in r_go["required_skill_groups"] for s in g["skills"]]
    assert "go" in skills_go

    r_no_ctx = _parse("Tìm nhân viên kế toán ở Hà Nội")
    skills_acc = [s for g in r_no_ctx["required_skill_groups"] for s in g["skills"]]
    assert "c" not in skills_acc
    assert "go" not in skills_acc


def test_parse_work_location_vs_candidate_location_and_vague_query():
    r_work = _parse("Tìm Backend Developer làm việc tại Đà Nẵng")
    assert r_work["work_location"] == "Đà Nẵng"
    assert r_work["candidate_location"] is None
    assert r_work["location"] is None

    r_vague = _parse("Tìm người giúp tôi")
    assert r_vague["intent"] == "CLARIFY_NEEDED"
    assert r_vague["needs_clarification"] is True


def test_parse_vietnamese_no_diacritics_and_out_of_taxonomy_role():
    r_no_acc = _parse("Tim nhan vien Marketing, uu tien biet Facebook Ads tai Da Nang")
    assert r_no_acc["intent"] == "SEARCH_CANDIDATES"
    assert r_no_acc["candidate_location"] == "Đà Nẵng"
    assert "facebook ads" in r_no_acc["preferred_skills"]

    r_custom = _parse("Tìm chuyên viên đấu thầu biết đọc hồ sơ mời thầu và dự toán")
    assert r_custom["intent"] == "SEARCH_CANDIDATES"
    assert r_custom["job_title"] is not None
