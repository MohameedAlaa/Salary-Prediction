"""Run: python -m pytest"""
from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

from cv_reader import read_cv

JOBS = ["Data Engineer", "Senior Data Engineer", "Software Engineer", "Director of Data Science"]


def test_reads_a_plain_cv():
    text = "Senior Data Engineer\n7+ years of professional experience\nBSc Computer Science\nBorn 4 May 1994\nGender: Female"
    assert read_cv(text, JOBS, date(2026, 6, 1)) == {
        "age": 32, "years_of_experience": 7, "gender": "Female",
        "education_level": "Bachelor's Degree", "job_title": "Senior Data Engineer",
    }


def test_leaves_out_what_a_cv_does_not_say():
    assert set(read_cv("Hello. I like cooking and I live in a big city.", JOBS).values()) == {None}


def test_does_not_mistake_other_words():
    found = read_cv("Scrum master. Managed a page of 45 items. The project took 3 years.", JOBS)
    assert found["education_level"] is found["age"] is found["years_of_experience"] is None


@pytest.fixture()
def app():
    return AppTest.from_file("app.py", default_timeout=60).run()


def result(app):
    return "".join(m.value for m in app.markdown if 'class="result-box"' in m.value)


def test_predicts_in_one_currency(app):
    app.button(key="btn_manual").click().run()
    assert not app.exception
    assert "$" in result(app) and "EGP" not in result(app)


def test_refuses_an_impossible_career(app):
    app.slider[0].set_value(20)
    app.slider[1].set_value(23)
    app.button(key="btn_manual").click().run()
    assert app.warning and not result(app)


def test_a_second_cv_replaces_the_first(app, monkeypatch):
    for name, text, title in [("a.txt", "Software Engineer, 5 years of experience", "Software Engineer"),
                              ("b.txt", "Data Engineer, 9 years of experience", "Data Engineer")]:
        app.file_uploader(key="cv_upload").set_value((name, text.encode(), "text/plain")).run()
        assert not app.exception and not app.error
        assert app.selectbox(key="cv_job").value == title
    assert app.slider(key="cv_yoe").value == 9
