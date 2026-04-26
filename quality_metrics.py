import re
from typing import List, Any, Union
import evaluate
from sklearn.metrics import f1_score


CONTRACTIONS = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "couldn'tve": "couldn't've",
    "couldnt've": "couldn't've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hadnt've": "hadn't've",
    "hadn'tve": "hadn't've",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hed've": "he'd've",
    "he'dve": "he'd've",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "Id've": "I'd've",
    "I'dve": "I'd've",
    "Im": "I'm",
    "Ive": "I've",
    "isnt": "isn't",
    "itd": "it'd",
    "itd've": "it'd've",
    "it'dve": "it'd've",
    "itll": "it'll",
    "let's": "let's",
    "maam": "ma'am",
    "mightnt": "mightn't",
    "mightnt've": "mightn't've",
    "mightn'tve": "mightn't've",
    "mightve": "might've",
    "mustnt": "mustn't",
    "mustve": "must've",
    "neednt": "needn't",
    "notve": "not've",
    "oclock": "o'clock",
    "oughtnt": "oughtn't",
    "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at",
    "shant": "shan't",
    "shed've": "she'd've",
    "she'dve": "she'd've",
    "she's": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've",
    "somebody'd": "somebodyd",
    "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll",
    "somebodys": "somebody's",
    "someoned": "someone'd",
    "someoned've": "someone'd've",
    "someone'dve": "someone'd've",
    "someonell": "someone'll",
    "someones": "someone's",
    "somethingd": "something'd",
    "somethingd've": "something'd've",
    "something'dve": "something'd've",
    "somethingll": "something'll",
    "thats": "that's",
    "thered": "there'd",
    "thered've": "there'd've",
    "there'dve": "there'd've",
    "therere": "there're",
    "theres": "there's",
    "theyd": "they'd",
    "theyd've": "they'd've",
    "they'dve": "they'd've",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "twas": "'twas",
    "wasnt": "wasn't",
    "wed've": "we'd've",
    "we'dve": "we'd've",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "whod've": "who'd've",
    "who'dve": "who'd've",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyll": "why'll",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've",
    "yall": "y'all",
    "yall'll": "y'all'll",
    "y'allll": "y'all'll",
    "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've",
    "youd": "you'd",
    "youd've": "you'd've",
    "you'dve": "you'd've",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}

MANUAL_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
_DIGIT_MAP = MANUAL_MAP

ARTICLES = {"a", "an", "the"}

PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
COMMA_STRIP = re.compile(r"(\d)(,)(\d)")

PUNCTUATION = [
    ";", "/", "[", "]", '"', "{", "}",
    "(", ")", "=", "+", "\\", "_", "-",
    ">", "<", "@", "`", ",", "?", "!",
]

ROUGE_METRIC = evaluate.load("rouge")

def extract_assistant_answer(decoded_text: str) -> str:
    text = decoded_text.strip()
    markers = [
        "ASSISTANT:",
        "Assistant:",
        "assistant:",
        "Answer:",
        "answer:",
    ]
    for marker in markers:
        if marker in text:
            text = text.split(marker, 1)[1].strip()
    return text.strip()


def clean_short_answer(text: str) -> str:
    text = extract_assistant_answer(text)
    text = re.sub(r"^\s*(the\s+)?answer\s+is\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*(it\s+is|it's)\s+", "", text, flags=re.IGNORECASE)
    text = text.strip().strip("\"'`“”‘’")
    text = re.split(r"[\n\r.]", text, maxsplit=1)[0].strip()
    return text.rstrip(".").strip()


def process_punctuation(text: str) -> str:
    out_text = text

    for punct in PUNCTUATION:
        if (punct + " " in text or " " + punct in text) or re.search(COMMA_STRIP, text):
            out_text = out_text.replace(punct, "")
        else:
            out_text = out_text.replace(punct, " ")

    out_text = PERIOD_STRIP.sub("", out_text, re.UNICODE)
    return out_text


def process_digit_article(text: str) -> str:
    out_words = []

    for word in text.lower().split():
        word = MANUAL_MAP.get(word, word)

        if word in ARTICLES:
            continue

        out_words.append(word)

    for idx, word in enumerate(out_words):
        if word in CONTRACTIONS:
            out_words[idx] = CONTRACTIONS[word]

    return " ".join(out_words)


def vqa_normalize(answer: Any) -> str:
    answer = str(answer)

    answer = answer.replace("\n", " ")
    answer = answer.replace("\t", " ")
    answer = answer.strip()

    answer = process_punctuation(answer)
    answer = process_digit_article(answer)

    return answer


def _normalize_scienceqa_label(text: str) -> int:
    norm = vqa_normalize(clean_short_answer(text))
    mapped_tokens = [_DIGIT_MAP.get(token, token) for token in norm.split()]
    mapped_text = " ".join(mapped_tokens)
    match = re.search(r"\d", mapped_text)
    if match:
        return int(match.group(0))
    return 0


def _rouge_l_f1_with_hf(prediction: str, reference: Union[str, List[str]]) -> float:
    rouge = ROUGE_METRIC

    if not (isinstance(reference, str) or isinstance(reference, list) and len(reference) > 0):
        raise TypeError("reference must be str or list[str]")

    if isinstance(reference, str):
        reference = [reference]

    score = ([
        rouge.compute(
            predictions=[prediction],
            references=[ref],
            use_stemmer=True
        )["rougeL"]
        for ref in reference
    ])

    return float(max(score))


def vqa_accuracy(prediction: Any, gt_answers: List[Any]) -> float:
    pred = vqa_normalize(clean_short_answer(str(prediction)))
    answers = [vqa_normalize(ans) for ans in gt_answers]

    if len(answers) == 0:
        return 0.0

    gt_acc = []

    for i in range(len(answers)):
        other_answers = answers[:i] + answers[i + 1:]
        matches = sum(ans == pred for ans in other_answers)
        acc = min(1.0, matches / 3.0)
        gt_acc.append(acc)

    return sum(gt_acc) / len(gt_acc)



def compute_quality_metric(dataset_name: str, predictions: List[str], references: List[object]) -> dict:
    dataset_name = dataset_name.strip()
    if len(predictions) != len(references):
        raise ValueError("Predictions and references must have the same length")

    if dataset_name == "COCO-Caption":
        scores = []
        for pred, ref in zip(predictions, references):
            if isinstance(ref, list):
                ref_list = [str(item) for item in ref]
            else:
                ref_list = [str(ref)]
            scores.append(_rouge_l_f1_with_hf(pred, ref_list))
        return {"quality_metric_name": "rouge_l", "quality_metric_value": sum(scores) / len(scores) if scores else 0.0}

    if dataset_name == "ScienceQA":
        y_pred = [_normalize_scienceqa_label(pred) for pred in predictions]
        y_true = [_normalize_scienceqa_label(str(ref)) for ref in references]
        if len(y_true) == 0:
            value = 0.0
        else:
            value = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        return {"quality_metric_name": "f1_macro", "quality_metric_value": value}

    if dataset_name == "TextVQA":
        sample_scores = []
        for pred, ref in zip(predictions, references):
            ref_list = ref if isinstance(ref, list) else [ref]
            sample_scores.append(vqa_accuracy(pred, ref_list))
        return {"quality_metric_name": "vqa_accuracy", "quality_metric_value": sum(sample_scores) / len(sample_scores) if sample_scores else 0.0}

    raise ValueError(f'Unknown dataset name: {dataset_name}')