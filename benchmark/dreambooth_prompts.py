"""Standard DreamBooth evaluation prompts (Ruiz et al. 2023).

Shared by generation and scoring. Copied verbatim from google/dreambooth
dataset/prompts_and_classes.txt (commit 4f887af, lines 39-95); '{0} {1}' is
the unique token followed by the class noun.
"""

UNIQUE_TOKEN = 'sks'

# DreamBooth subjects whose class is an animal use the live-subject list.
LIVE_CLASSES = ('cat', 'dog')

_COMMON = (
    'a {0} {1} in the jungle',
    'a {0} {1} in the snow',
    'a {0} {1} on the beach',
    'a {0} {1} on a cobblestone street',
    'a {0} {1} on top of pink fabric',
    'a {0} {1} on top of a wooden floor',
    'a {0} {1} with a city in the background',
    'a {0} {1} with a mountain in the background',
    'a {0} {1} with a blue house in the background',
    'a {0} {1} on top of a purple rug in a forest',
)
_TAIL = (
    'a red {0} {1}',
    'a purple {0} {1}',
    'a shiny {0} {1}',
    'a wet {0} {1}',
    'a cube shaped {0} {1}',
)

OBJECT_PROMPTS = _COMMON + (
    'a {0} {1} with a wheat field in the background',
    'a {0} {1} with a tree and autumn leaves in the background',
    'a {0} {1} with the Eiffel Tower in the background',
    'a {0} {1} floating on top of water',
    'a {0} {1} floating in an ocean of milk',
    'a {0} {1} on top of green grass with sunflowers around it',
    'a {0} {1} on top of a mirror',
    'a {0} {1} on top of the sidewalk in a crowded street',
    'a {0} {1} on top of a dirt road',
    'a {0} {1} on top of a white rug',
) + _TAIL

LIVE_PROMPTS = _COMMON + (
    'a {0} {1} wearing a red hat',
    'a {0} {1} wearing a santa hat',
    'a {0} {1} wearing a rainbow scarf',
    'a {0} {1} wearing a black top hat and a monocle',
    'a {0} {1} in a chef outfit',
    'a {0} {1} in a firefighter outfit',
    'a {0} {1} in a police outfit',
    'a {0} {1} wearing pink glasses',
    'a {0} {1} wearing a yellow shirt',
    'a {0} {1} in a purple wizard outfit',
) + _TAIL


def _templates(class_name):
    return LIVE_PROMPTS if class_name in LIVE_CLASSES else OBJECT_PROMPTS


def subject_prompts(class_name):
    """Generation prompts for a subject of this class, with the unique token."""
    return [t.format(UNIQUE_TOKEN, class_name) for t in _templates(class_name)]


def clip_text_prompts(class_name):
    """CLIP-T texts: prompts without the unique token, meaningless to CLIP."""
    return [
        t.format('', class_name).replace('  ', ' ')
        for t in _templates(class_name)
    ]
