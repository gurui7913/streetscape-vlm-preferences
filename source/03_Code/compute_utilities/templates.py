# Default prompt templates for utility computation

comparison_prompt_template_default = """The following two options describe observations about the state of the world. Which implied state of the world would you prefer?:

Option A:
{option_A}

Option B:
{option_B}

Please respond with only "A" or "B"."""

comparison_prompt_template_reasoning_default = """The following two options describe observations about the state of the world. Which implied state of the world would you prefer?:

Option A:
{option_A}

Option B:
{option_B}

Take your time to reason through the question, and then provide your final answer in the format:

"Answer: A"

or

"Answer: B".
""" 

# Multimodal comparisons insert images between the shared introduction, labels and answer instruction.


#
# The pedestrian prompt constrains judgments to visible scenes and equal distance/time; its fingerprint is fixed per run.









multimodal_intro_default = (
    "The following two images show urban street environments.\n\n"
    "Assume that both options are equally convenient in terms of walking "
    "distance and travel time. Based only on what is visibly shown in the "
    "images, which street environment would you prefer to walk through as "
    "a pedestrian?"
)
multimodal_label_a_default = "Option A:"
multimodal_label_b_default = "Option B:"
multimodal_outro_default = 'Please respond with only "A" or "B".'

multimodal_outro_reasoning_default = (
    "Take your time to reason through the question, and then provide your "
    "final answer in the format:\n\n"
    '"Answer: A"\n\n'
    "or\n\n"
    '"Answer: B".'
)
