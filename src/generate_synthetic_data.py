import random
import json
import re

# ===========================================
#  NAME / CITY / LOCATION LISTS
# ===========================================

FIRST_NAMES = [
    "pallavi","ananya","yash","dev","nikhil","sachin","ramesh","megha",
    "rahul","arjun","arvind","amit","manish","priya","suresh","neha",
    "varun","tanya","sanjay","soumy","rohan","ishita","sunita","dhruv"
]

LAST_NAMES = [
    "verma","chaudhary","gupta","rao","agarwal","sharma","patel","singh",
    "khan","joshi","das","iyer","reddy","nair","pillai","banerjee","kulkarni"
]

CITIES = [
    "noida","delhi","mumbai","chennai","jaipur","coimbatore",
    "pune","hyderabad","bangalore","surat","nagpur","gurgaon"
]

LOCATIONS = [
    "mg road","electronic city","banjara hills","salt lake","powai",
    "brigade road","koramangala","nehru place","civil lines","hitech city"
]

# ===========================================
# DIGIT WORD MAPS (for spoken credit card + phone)
# ===========================================

DIGITS = {
    "0":"zero","1":"one","2":"two","3":"three","4":"four",
    "5":"five","6":"six","7":"seven","8":"eight","9":"nine"
}

SPECIAL_DIGITS = ["oh", "double", "triple"]

def spoken_digit(d):
    r = random.random()
    if r < 0.15:
        return "oh"
    elif r < 0.30:
        return "double " + DIGITS[d]
    else:
        return DIGITS[d]

# ===========================================
#  SPOKEN CREDIT CARD GENERATION
# ===========================================

def gen_spoken_cc():
    digits = "".join(random.choice("0123456789") for _ in range(16))
    parts = []

    i = 0
    while i < len(digits):
        d = digits[i]
        # 20% chance of double (two digits spoken as "double nine")
        if random.random() < 0.15 and i < len(digits)-1:
            parts.append("double " + DIGITS[d])
            i += 2
        else:
            parts.append(spoken_digit(d))
            i += 1

    return " ".join(parts)

def gen_hybrid_cc():
    """Like stress: mix of '3071-4652 7305 9562'"""
    nums = "".join(random.choice("0123456789") for _ in range(16))
    return f"{nums[0:4]}-{nums[4:8]} {nums[8:12]} {nums[12:16]}"

def gen_cc():
    r = random.random()
    if r < 0.4:
        return gen_spoken_cc()
    elif r < 0.7:
        return gen_hybrid_cc()
    else:
        # normal CC (rare)
        nums = "".join(random.choice("0123456789") for _ in range(16))
        return f"{nums[0:4]} {nums[4:8]} {nums[8:12]} {nums[12:16]}"

# ===========================================
# SPOKEN PHONE NUMBER
# ===========================================

def gen_phone():
    digits = "".join(random.choice("0123456789") for _ in range(10))
    out = []
    i = 0
    while i < len(digits):
        if random.random() < 0.15 and i < 9:
            out.append("double " + DIGITS[digits[i]])
            i += 2
        else:
            if random.random() < 0.10:
                out.append("oh")
            else:
                out.append(DIGITS[digits[i]])
            i += 1

    # 30% return pure numeric string to match stress variation
    if random.random() < 0.3:
        return digits

    return " ".join(out)

# ===========================================
# SPOKEN EMAIL
# ===========================================

def gen_email(name):
    base = name.replace(" ", ".")
    domains = [
        "gmail.com","yahoo.com","hotmail.com","rediffmail.com",
        "outlook.com","protonmail.co.in"
    ]
    email = f"{base}@{random.choice(domains)}"

    r = random.random()
    if r < 0.3:
        # spoken: replace . and @
        email = email.replace(".", " dot ").replace("@", " at ")
    elif r < 0.6:
        # space-separated characters like stress
        email = " ".join(email.replace(".", " dot ").replace("@", " at "))

    return email

# ===========================================
# DATES (stress uses spoken + numeric)
# ===========================================

DATE_POOL = [
    "15 of may 2026",
    "24 of april 2025",
    "28 january 2024",
    "21 march 2026",
    "3 of october 2023",
    "12 of september 2026",
    "17th november 2024",
    "5th april 2022"
]

def gen_date():
    return random.choice(DATE_POOL)

# ===========================================
# TEMPLATES (stress-style)
# ===========================================

TEMPLATES = [
    "haan so my naam is {PERSON_NAME} and main rehte in {CITY} we will meet on {DATE}",
    "uh actually my old card number maybe is {CREDIT_CARD} i am not sure and my new phone is {PHONE} also send email to {EMAIL} please",
    "this is regarding order id 12{RANDOM3} and i checked it two three times already",
    "please send email to {EMAIL} my phone is {PHONE}",
    "my new number is {PHONE} and email id is {EMAIL}"
]

def random_name():
    return random.choice(FIRST_NAMES) + " " + random.choice(LAST_NAMES)

# ===========================================
# Build example with correct spans
# ===========================================

def build_example(i):
    template = random.choice(TEMPLATES)

    fields = {}

    if "{PERSON_NAME}" in template:
        fields["PERSON_NAME"] = random_name()

    if "{CITY}" in template:
        fields["CITY"] = random.choice(CITIES)

    if "{CREDIT_CARD}" in template:
        fields["CREDIT_CARD"] = gen_cc()

    if "{PHONE}" in template:
        fields["PHONE"] = gen_phone()

    if "{EMAIL}" in template:
        name = fields.get("PERSON_NAME", random_name())
        fields["EMAIL"] = gen_email(name)

    if "{DATE}" in template:
        fields["DATE"] = gen_date()

    if "{RANDOM3}" in template:
        fields["RANDOM3"] = "".join(random.choice("0123456789") for _ in range(3))

    # Construct full text
    text = template
    for key, val in fields.items():
        text = text.replace("{" + key + "}", val)

    # Create entity spans
    entities = []
    for key, val in fields.items():
        if key == "RANDOM3":
            continue
        start = text.index(val)
        end = start + len(val)
        entities.append({"start": start, "end": end, "label": key})

    return {"id": f"synthetic_{i}", "text": text, "entities": entities}

# ===========================================
# GENERATE FILE
# ===========================================

def generate(n=80, out="train_stress_aug.jsonl"):
    with open(out, "w") as f:
        for i in range(n):
            ex = build_example(i)
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    generate()
