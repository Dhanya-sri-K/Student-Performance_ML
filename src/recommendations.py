def generate_recommendations(
    study_hours: float,
    attendance: float,
    sleep_hours: float,
    previous_score: float,
    assignments: float,
    predicted_score: float,
) -> list[dict]:
    """Rule-based academic improvement suggestions."""
    tips = []

    if study_hours < 4:
        tips.append(
            {
                "area": "Study habits",
                "priority": "High",
                "suggestion": "Increase daily study time to at least 4–6 hours with focused sessions.",
            }
        )
    elif study_hours < 6:
        tips.append(
            {
                "area": "Study habits",
                "priority": "Medium",
                "suggestion": "Aim for 6+ hours of study per day during exam periods.",
            }
        )

    if attendance < 85:
        tips.append(
            {
                "area": "Attendance",
                "priority": "High",
                "suggestion": "Improve class attendance to 90%+ to avoid missing key concepts.",
            }
        )

    if sleep_hours < 6:
        tips.append(
            {
                "area": "Wellness",
                "priority": "High",
                "suggestion": "Target 7–8 hours of sleep for better focus and memory retention.",
            }
        )
    elif sleep_hours > 9:
        tips.append(
            {
                "area": "Wellness",
                "priority": "Low",
                "suggestion": "Balance rest with active study blocks to maintain productivity.",
            }
        )

    if previous_score < 60:
        tips.append(
            {
                "area": "Foundational skills",
                "priority": "High",
                "suggestion": "Review prior topics and consider tutoring for weak subjects.",
            }
        )

    if assignments < 80:
        tips.append(
            {
                "area": "Assignments",
                "priority": "Medium",
                "suggestion": "Complete pending assignments; they often contribute significantly to grades.",
            }
        )

    if predicted_score < 50:
        tips.append(
            {
                "area": "Support",
                "priority": "High",
                "suggestion": "Meet with an academic advisor for a personalized improvement plan.",
            }
        )
    elif predicted_score < 70:
        tips.append(
            {
                "area": "Goals",
                "priority": "Medium",
                "suggestion": "Set weekly targets and track progress using a study planner.",
            }
        )

    if not tips:
        tips.append(
            {
                "area": "Maintenance",
                "priority": "Low",
                "suggestion": "Keep current habits; explore advanced topics or peer mentoring.",
            }
        )

    return tips
