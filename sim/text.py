"""
sim/text.py
SYNTHETIC customer complaints in English, Hindi (Devanagari) and Hinglish (Hindi in Roman letters).
Each complaint = one core sentence template + optional prefix/suffix + optional emoji + typos, and sometimes a
second clause from ANOTHER category (an ambiguous complaint). A few labels are flipped on purpose (label noise).
Every template has an id so the NLP evaluation can hold out whole templates ("hard test": sentences the model
has never seen in any form).  This is synthetic text: use data/real/complaints_real.csv for a real-text check.
"""
import numpy as np

CATS = ["spoilage", "late_delivery", "missing_item", "wrong_item", "payment_issue", "damaged_packaging", "rider_behaviour"]
LANGS = ["en", "hinglish", "hi"]

CORE = {
 "en": {
  "spoilage": ["The ice cream arrived completely melted", "Frozen momos were spoiled and smelled bad", "Milk has curdled, looks expired",
               "Kulfi had melted into liquid", "Frozen items were not cold at all", "Curd is sour and has gone bad",
               "Cold items came warm, not safe to eat", "The packet was rotten when opened", "Vegetables were rotten and mushy"],
  "late_delivery": ["Delivery was very late", "Promised 10 minutes but it took half an hour", "Order has still not arrived",
                    "Rider reached way too late", "Why was there such a long delay", "ETA kept increasing and the order came late",
                    "Been waiting for an hour now", "Items did not arrive on time", "Delivery was slow despite the 10 minute promise"],
  "missing_item": ["One item was missing from my order", "My {item} is missing", "There were fewer items in the bag",
                   "Two items are missing", "Charged for everything but the order was incomplete", "{item} was not in the bag at all",
                   "Received an incomplete order", "It is on the bill but not in the box", "Some items were left out"],
  "wrong_item": ["You sent the wrong item", "I ordered {item} but got something else", "A different brand was sent without asking",
                 "Got someone else's order", "The size is different from what I ordered", "Substitute item sent without telling me",
                 "Wrong flavour delivered", "Ordered one thing, received another", "Item does not match my order"],
  "payment_issue": ["Money was deducted but no order was placed", "I was charged twice", "UPI shows failed but money got cut",
                    "Refund has still not arrived", "Payment keeps failing again and again", "Card charged but order cancelled",
                    "Payment got stuck at checkout", "Wrong amount was charged", "Coupon applied but discount not given"],
  "damaged_packaging": ["The packet was torn", "Box was crushed", "Bottle was leaking", "Eggs were broken", "Seal was already opened",
                        "Bag was wet and torn", "Chips packet was completely crushed", "Cap was loose and everything spilled",
                        "Packaging was very poor"],
  "rider_behaviour": ["The rider was rude", "Rider did not pick up my call", "Rider went to the wrong place",
                      "Delivery guy threw the bag at the gate", "Rider asked for extra money", "Rider marked delivered without delivering",
                      "Rider behaviour was not okay", "Rider refused to come up to my floor", "Rider asked for OTP before handing over"],
 },
 "hinglish": {
  "spoilage": ["ice cream pura melt hoke aaya", "momos kharab the, smell aa rahi thi", "doodh phat gaya, expire lag raha hai",
               "kulfi pighal gayi thi yaar", "frozen items thande nahi the bilkul", "dahi khatta hai, kharab ho gaya",
               "cold items garam aaye, khane layak nahi", "packet sada hua nikla", "sabzi sadi hui thi"],
  "late_delivery": ["delivery bohot late aayi", "10 min bola tha, aadha ghanta laga diya", "order abhi tak nahi aaya",
                    "rider kaafi late pahuncha", "itni der kyun hui bhai", "ETA badhta hi gaya order late aaya",
                    "ek ghante se wait kar raha hu", "time pe nahi pahuncha saaman", "delivery slow thi 10 minute ka promise tha"],
  "missing_item": ["ek item order me nahi aaya", "mera {item} missing hai", "bag me saaman kam tha", "do cheezein gayab hain",
                   "paisa pura liya par saaman adhura", "{item} bag me tha hi nahi", "order adhura mila",
                   "bill me hai par dabbe me nahi", "kuch saaman chhut gaya"],
  "wrong_item": ["galat saaman bhej diya", "maine {item} manga tha dusra aa gaya", "dusra brand bhej diya bina pooche",
                 "order kisi aur ka aa gaya", "size alag hai jo manga tha usse", "substitute item bina bataye bhej diya",
                 "galat flavour aa gaya", "manga kuch aur mila kuch aur", "item match nahi karta"],
  "payment_issue": ["payment cut gaya par order nahi bana", "do baar paise kat gaye", "UPI fail dikha raha hai par paise kate",
                    "refund abhi tak nahi aaya", "payment baar baar fail ho raha hai", "card se paise kate order cancel ho gaya",
                    "checkout pe payment atak gaya", "galat amount charge hua", "coupon laga par discount nahi mila"],
  "damaged_packaging": ["packet fata hua aaya", "dabba pichka hua tha", "bottle leak ho rahi thi", "ande toote hue the",
                        "seal khuli hui thi", "bag geela aur fata tha", "chips ka packet pura churra",
                        "dhakkan dheela tha sab beh gaya", "packing bahut kharab thi"],
  "rider_behaviour": ["rider ne badtameezi ki", "rider ne call nahi uthaya", "rider galat jagah chala gaya",
                      "delivery boy ne saaman gate pe fenk diya", "rider ne extra paise maange",
                      "rider ne bina diye delivered mark kar diya", "rider ka behaviour theek nahi tha",
                      "rider ne lift tak aane se mana kiya", "rider ne OTP bina diye maanga"],
 },
 "hi": {
  "spoilage": ["आइसक्रीम पूरी पिघली हुई आई", "फ्रोजन मोमोज़ खराब हो चुके थे, बदबू आ रही थी", "दूध फट गया, एक्सपायर लग रहा है",
               "कुल्फी पिघल गई थी", "फ्रोज़न आइटम गर्म आया, खाने लायक नहीं", "दही खट्टा है, खराब हो गया",
               "ठंडा सामान बिल्कुल ठंडा नहीं था", "पैकेट सड़ा हुआ निकला", "सब्ज़ी सड़ी हुई थी"],
  "late_delivery": ["डिलीवरी बहुत देर से आई", "10 मिनट बोला था, आधा घंटा लग गया", "ऑर्डर अभी तक नहीं आया",
                    "राइडर काफी लेट पहुंचा", "इतनी देरी क्यों हुई", "डिलीवरी का टाइम बार-बार बढ़ता रहा",
                    "घंटे भर से इंतज़ार कर रहा हूँ", "समय पर नहीं पहुंचा सामान", "ETA बदलता रहा और ऑर्डर लेट आया"],
  "missing_item": ["एक आइटम ऑर्डर में नहीं आया", "मेरा {item} मिसिंग है", "बैग में सामान कम था", "दो चीज़ें गायब हैं",
                   "पैसे पूरे लिए पर सामान अधूरा भेजा", "{item} बैग में था ही नहीं", "ऑर्डर अधूरा मिला",
                   "बिल में है पर डिब्बे में नहीं", "कुछ सामान छूट गया"],
  "wrong_item": ["गलत सामान भेज दिया", "मैंने {item} मंगाया था पर दूसरा आया", "दूसरा ब्रांड भेज दिया बिना पूछे",
                 "ऑर्डर किसी और का आया", "साइज़ अलग है जो मंगाया था उससे", "सब्स्टीट्यूट आइटम बिना बताए भेजा",
                 "गलत फ्लेवर आया", "मंगाया कुछ और, मिला कुछ और", "आइटम मेल नहीं खाता"],
  "payment_issue": ["पेमेंट कट गया पर ऑर्डर नहीं बना", "दो बार पैसे कट गए", "UPI फेल हो गया लेकिन पैसे कटे",
                    "रिफंड अभी तक नहीं आया", "पेमेंट बार-बार फेल हो रहा है", "कार्ड से पैसे कटे ऑर्डर कैंसिल",
                    "चेकआउट पर पेमेंट अटक गया", "गलत अमाउंट चार्ज हुआ", "कूपन लगा पर डिस्काउंट नहीं मिला"],
  "damaged_packaging": ["पैकेट फटा हुआ आया", "डिब्बा पिचका हुआ था", "बोतल लीक हो रही थी", "अंडे टूटे हुए थे",
                        "सील खुली हुई थी", "बैग गीला और फटा था", "चिप्स का पैकेट पूरा चूरा",
                        "ढक्कन ढीला था सब बह गया", "पैकिंग बहुत खराब थी"],
  "rider_behaviour": ["राइडर ने बदतमीज़ी की", "राइडर ने कॉल नहीं उठाया", "राइडर गलत जगह पर चला गया",
                      "डिलीवरी बॉय ने सामान गेट पर फेंक दिया", "राइडर ने एक्स्ट्रा पैसे मांगे",
                      "राइडर बिना दिए ही डिलीवर्ड मार्क कर दिया", "राइडर का व्यवहार ठीक नहीं था",
                      "राइडर ने लिफ्ट तक आने से मना किया", "राइडर ने OTP बिना दिए मांगा"],
 },
}
ITEMS = {"en": ["milk", "bread", "chips", "paneer", "eggs", "coke", "ice cream", "atta"],
         "hinglish": ["milk", "bread", "chips", "paneer", "ande", "coke", "ice cream", "atta"],
         "hi": ["दूध", "ब्रेड", "चिप्स", "पनीर", "अंडे", "कोक", "आइसक्रीम", "आटा"]}
PREFIX = {"en": ["", "", "", "Order #{n}: ", "Hi, ", "Please help. ", "Very disappointed. ", "Urgent - "],
          "hinglish": ["", "", "", "Order #{n}: ", "Hi, ", "Please help yaar. ", "Bahut bura experience. ", "Urgent - "],
          "hi": ["", "", "", "ऑर्डर #{n}: ", "हेलो, ", "प्लीज़ मदद करो। ", "बहुत गुस्सा आ रहा है। "]}
SUFFIX = {"en": ["", "", "", " Refund please.", " Not happy.", " Fix this.", " Third time this week."],
          "hinglish": ["", "", "", " Refund do please.", " Not happy yaar.", " Fix karo.", " Is hafte teesri baar."],
          "hi": ["", "", "", " रिफंड दीजिए।", " संतुष्ट नहीं हूँ।", " ठीक कीजिए।", " इस हफ्ते तीसरी बार।"]}
EMOJI = ["", "", "", "", "", " 😡", " 🙏", " !!!", " 😤", " 🤬", " 😢"]
JOIN = {"en": " and also ", "hinglish": " aur saath me ", "hi": " और साथ में "}
HOLDOUT_IDX = (7, 8)          # template indices reserved for the "unseen templates" hard test


def typo(word, rng):
    if len(word) < 4:
        return word
    i = int(rng.integers(1, len(word) - 1))
    kind = int(rng.integers(0, 3))
    if kind == 0:
        return word[:i] + word[i + 1:]
    if kind == 1:
        return word[:i] + word[i] + word[i:]
    return word[:i] + word[i + 1] + word[i] + word[i + 2:] if i + 2 <= len(word) else word


def make_one(rng, cat=None, lang=None, allow_idx=None):
    """Returns (text, label, language, template_id)."""
    lang = lang or str(rng.choice(LANGS, p=[.35, .45, .20]))
    cat = cat or str(rng.choice(CATS))
    pool = CORE[lang][cat]
    idx = int(rng.integers(0, len(pool))) if allow_idx is None else int(rng.choice(allow_idx))
    text = pool[idx].replace("{item}", str(rng.choice(ITEMS[lang])))
    if rng.random() < 0.10:                                  # ambiguous: a second problem mentioned too
        other = str(rng.choice([c for c in CATS if c != cat]))
        extra = CORE[lang][other][int(rng.integers(0, 7))].replace("{item}", str(rng.choice(ITEMS[lang])))
        text = text + JOIN[lang] + extra[0].lower() + extra[1:]
    text = str(rng.choice(PREFIX[lang])).replace("{n}", str(int(rng.integers(1000, 99999)))) + text
    text += str(rng.choice(SUFFIX[lang])) + str(rng.choice(EMOJI))
    if lang != "hi" and rng.random() < 0.55:
        text = " ".join(typo(w, rng) if rng.random() < 0.07 else w for w in text.split(" "))
    if rng.random() < 0.25 and lang != "hi":
        text = text.lower()
    label = cat
    if rng.random() < 0.03:                                  # label noise
        label = str(rng.choice([c for c in CATS if c != cat]))
    return text, label, lang, "%s|%s|%d" % (lang, cat, idx)


def make_corpus(n, seed=1, holdout_only=False, exclude_holdout=False):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        if holdout_only:
            rows.append(make_one(rng, allow_idx=HOLDOUT_IDX))
        elif exclude_holdout:
            rows.append(make_one(rng, allow_idx=list(range(7))))
        else:
            rows.append(make_one(rng))
    return rows
