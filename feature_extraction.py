import numpy as np
from itertools import combinations

EPS = 1e-8

ANGLE_TRIPLETS = [
    (1, 2, 3),
    (2, 3, 4),
    (0, 5, 6),
    (5, 6, 7),
    (6, 7, 8),
    (0, 9, 10),
    (9, 10, 11),
    (10, 11, 12),
    (0, 13, 14),
    (13, 14, 15),
    (14, 15, 16),
    (0, 17, 18),
    (17, 18, 19),
    (18, 19, 20)
]

TIPS = [4, 8, 12, 16, 20]

DIST_PAIRS = (
    [(0, tip) for tip in TIPS]
    + list(combinations(TIPS, 2))
)


# Extract 42 features from one hand
def extract_hand_features(hand_landmarks):

    coords = np.array(
        [[lm.x, lm.y] for lm in hand_landmarks],
        dtype=np.float32
    )

    # Wrist-relative normalization
    coords = coords - coords[0]

    # Scale normalization
    scale = np.max(np.abs(coords))

    if scale > 0:
        coords = coords / scale

    return coords.flatten()


# Extract 84 features from two hand slots
def extract_84_features_corrected(result):

    features = [
        np.zeros(42, dtype=np.float32),
        np.zeros(42, dtype=np.float32)
    ]

    detected_hands = []

    for landmarks in result.hand_landmarks:

        hand_features = extract_hand_features(landmarks)

        avg_x = np.mean([
            lm.x for lm in landmarks
        ])

        detected_hands.append((avg_x, hand_features))

    # Sort hands from left to right
    detected_hands.sort(key=lambda item: item[0])

    if len(detected_hands) == 1:

        avg_x, hand_features = detected_hands[0]

        slot = 0 if avg_x < 0.5 else 1

        features[slot] = hand_features

    elif len(detected_hands) >= 2:

        features[0] = detected_hands[0][1]
        features[1] = detected_hands[1][1]

    return np.concatenate(features)


# Convert 84 coordinates into 142 features
def compute_features(coords):

    coords = np.asarray(coords, dtype=np.float64)

    if coords.ndim != 2 or coords.shape[1] != 84:
        raise ValueError("Expected input shape (n, 84)")

    output = []

    for row in coords:

        hands = row.reshape(2, 21, 2)

        angles = []
        distances = []

        for hand in hands:

            if not np.any(hand):
                angles.extend([0.0] * 14)
                distances.extend([0.0] * 15)
                continue

            # Calculate joint angles
            for i, j, k in ANGLE_TRIPLETS:

                v1 = hand[i] - hand[j]
                v2 = hand[k] - hand[j]

                denom = (
                    np.linalg.norm(v1)
                    * np.linalg.norm(v2)
                )

                if denom <= EPS:
                    angle = 0.0
                else:
                    cosine = np.dot(v1, v2) / denom
                    cosine = np.clip(cosine, -1, 1)
                    angle = np.degrees(np.arccos(cosine))

                angles.append(angle)

            # Calculate landmark distances
            for i, j in DIST_PAIRS:

                distance = np.linalg.norm(
                    hand[i] - hand[j]
                )

                distances.append(distance)

        features = np.concatenate([
            row,
            angles,
            distances
        ])

        output.append(features)

    return np.asarray(output)


# Test feature extraction
if __name__ == "__main__":

    sample = np.zeros((1, 84))

    features = compute_features(sample)

    print("Input shape:", sample.shape)
    print("Output shape:", features.shape)
    print("All values finite:", np.isfinite(features).all())

    assert features.shape == (1, 142)

    print("Feature extraction successful!")