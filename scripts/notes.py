"""Deterministic templated notes for the synthetic cases (MODULES M2, ADR-008).

Each element has `done` (documented), `negation` (declined / not attempted) and `planned`
(only planned, not done) phrasings. A NotePlan picks one phrasing per element, so every
mutation can re-render the note and the label stays true by construction.
"""

import random

TEMPLATES: dict[str, dict[str, list[str]]] = {
    "B3": {
        "done": [
            "Completed a six-month physician-supervised weight management program without lasting weight loss.",
            "Medical weight-loss treatment under physician supervision was unsuccessful and the weight was regained.",
            "Took part in a supervised dietitian program for most of a year, but the weight loss failed to last.",
            "A medically supervised diet and exercise program was finished and the patient regained the lost weight.",
            "Prior physician-supervised treatment for obesity was unsuccessful, with weight regained after the program ended.",
            "Followed a structured medical weight-management program for several months, and the result was unsuccessful.",
        ],
        "negation": [
            "No prior medical weight-loss treatment has been attempted.",
            "The patient has never tried a supervised weight management program.",
            "Patient declined a referral to a medical weight-loss program and no treatment was started.",
        ],
        "planned": [
            "A supervised weight management program will be started after this evaluation is complete.",
            "Referral to a medical weight-loss program is scheduled and treatment has not yet begun.",
            "The patient plans to enroll in a physician-supervised program at some point next year.",
        ],
    },
    "L6a": {
        "done": [
            "Reviewed screening criteria with the patient and confirmed eligibility for lung cancer screening.",
            "Eligibility for low dose CT screening was verified during today's counseling visit.",
            "Determined the patient is eligible for annual lung cancer screening after reviewing the history.",
            "The counseling visit confirmed that the patient meets the eligibility criteria for screening.",
            "Screening eligibility was checked and documented with the patient during this visit.",
            "Completed an eligibility determination for lung cancer screening at the counseling visit.",
        ],
        "negation": [
            "Eligibility for screening was not determined because the patient refused the counseling visit.",
            "The patient declined to review screening eligibility during this encounter.",
            "Screening eligibility was not assessed at this encounter and remains undetermined.",
        ],
        "planned": [
            "Eligibility for screening will be confirmed at the next visit once records arrive.",
            "A review of screening eligibility is scheduled for a later appointment.",
            "The team plans to determine eligibility after outside records have been received.",
        ],
    },
    "L6b": {
        "done": [
            "A shared decision-making discussion was held using a printed decision aid.",
            "We went through the decision aid together covering benefits and harms of screening.",
            "Shared decision-making took place with the help of a decision aid reviewed line by line.",
            "The patient and clinician used a decision aid to weigh the benefits and harms of screening.",
            "Used a patient decision aid during a shared decision-making conversation about screening.",
            "Walked through a decision aid with the patient as part of the shared decision-making visit.",
        ],
        "negation": [
            "Patient declined to review a decision aid and preferred to proceed without it.",
            "The patient refused the decision aid and wished to skip shared decision-making.",
            "No decision aid was used and shared decision-making was not carried out at this visit.",
        ],
        "planned": [
            "A decision aid will be reviewed with the patient at the next visit.",
            "Shared decision-making with a decision aid is scheduled for a follow-up appointment.",
            "The team plans to go over a decision aid with the patient at a later date.",
        ],
    },
    "L6c": {
        "done": [
            "Discussed the importance of annual screening adherence, how existing comorbidities affect screening, and the patient's willingness to undergo diagnosis and treatment.",
            "Counseled on adherence to yearly screening, the effect of other health conditions, and the ability to undergo diagnosis and treatment.",
            "Reviewed with the patient the need for annual screening adherence, the impact of comorbidities, and willingness to proceed with treatment if needed.",
            "We covered annual screening adherence, the influence of comorbidities, and whether the patient is able and willing to undergo workup and treatment.",
            "The visit included counseling on staying adherent to annual screening and on how comorbidities may affect later treatment.",
            "Talked through annual adherence, comorbidity impact, and the patient's ability and willingness to undergo diagnosis and treatment.",
        ],
        "negation": [
            "Adherence to annual screening and the impact of comorbidities were not discussed at this visit.",
            "The patient declined to discuss annual screening adherence or treatment willingness.",
            "Counseling on adherence and comorbidities was not done because the visit was cut short.",
        ],
        "planned": [
            "Adherence to annual screening and comorbidity impact will be discussed at the next visit.",
            "A conversation about annual adherence and treatment willingness is scheduled for a later appointment.",
            "The team plans to counsel on adherence and comorbidities once the patient returns.",
        ],
    },
    "L6d_current": {
        "done": [
            "Counseled on the importance of quitting smoking and offered cessation medication and a quitline referral.",
            "Smoking cessation counseling was provided and the patient was encouraged to quit.",
            "Discussed the importance of smoking cessation and gave information on quit support options.",
            "The clinician counseled the patient on stopping smoking and offered cessation resources.",
            "Reviewed ways to quit smoking, including medication and counseling, during this visit.",
            "Provided cessation counseling to the patient who currently smokes and stressed the importance of quitting.",
        ],
        "negation": [
            "Patient declined smoking cessation counseling when it was offered at this visit.",
            "Cessation counseling was not provided at this encounter for the patient who smokes.",
            "The patient refused to talk about quitting smoking during the visit.",
        ],
        "planned": [
            "Smoking cessation counseling will be provided at the next visit.",
            "A cessation counseling session is scheduled for a later appointment.",
            "The team plans to discuss quitting smoking once the patient is ready to return.",
        ],
    },
    "L6d_former": {
        "done": [
            "Counseled on the importance of staying abstinent from smoking.",
            "Discussed the importance of maintaining smoking abstinence since the patient quit.",
            "Reinforced the importance of remaining abstinent from cigarette smoking at this visit.",
            "The clinician counseled the former smoker on keeping up smoking abstinence.",
            "Praised the patient's progress and counseled on continuing to avoid cigarette smoking.",
            "Reviewed the importance of maintaining abstinence from smoking to protect lung health.",
        ],
        "negation": [
            "Counseling on maintaining smoking abstinence was not provided at this visit.",
            "The patient declined to discuss staying abstinent from smoking during this encounter.",
            "Abstinence counseling was not done because the patient refused to discuss smoking.",
        ],
        "planned": [
            "Counseling on maintaining smoking abstinence will be offered at the next visit.",
            "A discussion about staying abstinent from smoking is scheduled for a later appointment.",
            "The team plans to counsel on smoking abstinence when the patient returns.",
        ],
    },
}

FILLER: list[str] = [
    "Vitals were reviewed and recorded by the nursing staff at the start of the visit.",
    "The medication list was reconciled with the patient during the encounter.",
    "Allergies were confirmed and the problem list was updated by the clinician.",
    "The patient arrived on time and was accompanied by a family member.",
    "Recent outside records were reviewed and filed in the chart for reference.",
    "The patient had no further questions and left in stable condition.",
]

NotePlan = dict[str, dict]

LDCT_ELEMENTS = ("L6a", "L6b", "L6c", "L6d")


def template_key(element: str, smoking_status: str | None) -> str:
    return (
        f"L6d_{'current' if smoking_status == 'current' else 'former'}"
        if element == "L6d"
        else element
    )


def new_plan(policy_id: str, smoking_status: str | None, rng: random.Random) -> NotePlan:
    """All elements `done`, with seeded phrasing variants and filler picks."""
    if policy_id == "ncd_100_1":
        return {
            "B3": {"mode": "done", "variant": rng.randrange(6)},
            "filler": [rng.randrange(len(FILLER))],
        }
    plan: NotePlan = {e: {"mode": "done", "variant": rng.randrange(6)} for e in LDCT_ELEMENTS}
    plan["filler"] = rng.sample(range(len(FILLER)), 2)
    return plan


def _sentence(element: str, plan: NotePlan, smoking_status: str | None) -> str | None:
    step = plan[element]
    if step["mode"] == "absent":
        return None
    pool = TEMPLATES[template_key(element, smoking_status)][step["mode"]]
    return pool[step["variant"] % len(pool)]


def render(policy_id: str, plan: NotePlan, smoking_status: str | None) -> str | None:
    """Deterministic note text. Bariatric with B3 absent returns None (no note)."""
    if policy_id == "ncd_100_1":
        b3 = _sentence("B3", plan, smoking_status)
        return None if b3 is None else f"{b3} {FILLER[plan['filler'][0]]}"
    first, last = plan["filler"]
    parts = [FILLER[first]]
    parts += [s for e in LDCT_ELEMENTS if (s := _sentence(e, plan, smoking_status))]
    parts.append(FILLER[last])
    return " ".join(parts)
