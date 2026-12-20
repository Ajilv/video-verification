"""Random challenge generation.

The challenge is what makes a pre-recorded video useless: the head-movement
order and the digits are drawn fresh for every session from a cryptographic
source, and the session is single-use with a short expiry.
"""

import secrets

from app.modules.verification.models import Challenge, ChallengeStep, HeadAction

ACTION_POOL: tuple[HeadAction, ...] = (
    HeadAction.TURN_LEFT,
    HeadAction.TURN_RIGHT,
    HeadAction.LOOK_UP,
)

_INSTRUCTIONS: dict[HeadAction, str] = {
    HeadAction.TURN_LEFT: "Slowly turn your head to your left, then look back at the camera.",
    HeadAction.TURN_RIGHT: "Slowly turn your head to your right, then look back at the camera.",
    HeadAction.LOOK_UP: "Slowly look up, then look back at the camera.",
}


def generate_challenge(
    action_count: int, digit_count: int, rng: secrets.SystemRandom | None = None
) -> Challenge:
    """Draw a fresh random challenge.

    Actions are distinct, so a user is never asked to repeat the same move.

    Digits are drawn from 1-9 with no digit next to itself. Both rules come from
    running real speech through Whisper: zero is said as "zero", "oh" or
    "nought" and came back as "O", "low" or "too"; a repeated digit invites
    "double five", which came back as "W" or "Double 948". A 4-digit code
    still has 9 x 8 x 8 x 8 = 4,608 values, and a session is single use with a
    three-minute life, so guessing it ahead of time is not practical.

    Args:
        action_count: How many head movements to ask for (1 to 3).
        digit_count: How many digits to ask the user to say (3 to 8).
        rng: Random source, injectable for tests. Defaults to the OS CSPRNG.

    Returns:
        The challenge.

    Raises:
        ValueError: If a count is outside its allowed range.
    """
    if not 1 <= action_count <= len(ACTION_POOL):
        raise ValueError(f"action_count must be between 1 and {len(ACTION_POOL)}")
    if not 3 <= digit_count <= 8:
        raise ValueError("digit_count must be between 3 and 8")

    rand = rng or secrets.SystemRandom()
    actions = rand.sample(list(ACTION_POOL), action_count)

    digits: list[str] = []
    while len(digits) < digit_count:
        candidate = str(rand.randrange(1, 10))
        if digits and digits[-1] == candidate:
            continue
        digits.append(candidate)

    return Challenge(actions=actions, digits="".join(digits))


def challenge_steps(challenge: Challenge) -> list[ChallengeStep]:
    """The ordered steps a client shows: each head movement, then the digits.

    Args:
        challenge: The challenge to describe.

    Returns:
        One step per head action, followed by one speak-digits step.
    """
    steps = [
        ChallengeStep(type="head_action", action=action, instruction=_INSTRUCTIONS[action])
        for action in challenge.actions
    ]
    spaced = " - ".join(challenge.digits)
    steps.append(
        ChallengeStep(
            type="speak_digits",
            digits=challenge.digits,
            instruction=(
                f"Look at the camera and read these digits out loud, one at a time: {spaced}"
            ),
        )
    )
    return steps
