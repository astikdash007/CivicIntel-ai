from app.models import (
    CitizenSubmission,
    CivicIssue,
    City,
    CityProfile,
)


def test_citizen_submission():
    submission = CitizenSubmission(
        text="No drinking water in Ward 7",
        language="en",
        location="Ward 7",
    )

    assert submission.text == "No drinking water in Ward 7"
    assert submission.location == "Ward 7"


def test_civic_issue():
    issue = CivicIssue(
        issue_id="issue-001",
        original_text="No drinking water in Ward 7",
        category="Water",
        issue_type="drinking_water",
        urgency="high",
    )

    assert issue.category == "Water"
    assert issue.urgency == "high"


def test_city_profile():
    city = City(
        city_id="koraput",
        name="Koraput",
        state="Odisha",
    )

    profile = CityProfile(
        city=city,
        population=100000,
        literacy_rate=70.0,
        terrain="hilly",
        primary_occupations=["agriculture"],
    )

    assert profile.city.name == "Koraput"
    assert profile.terrain == "hilly"