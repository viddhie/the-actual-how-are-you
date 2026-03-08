from flask import Flask, render_template, request, redirect, url_for, session
import os
import joblib
import numpy as np

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', '650adb54fd41501cfb6e96172c85e3f8b87e91bbbf78642ad24ce2529b22e0c7')

# ── Global never-repeat trackers (persist across sessions) ──
_global_used = {'result': {}, 'suggestions': {}, 'warm': {}, 'card': {}}


# ─────────────────────────────────────────────
#  LOAD ML MODEL
# ─────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'mental_health_model.pkl')

try:
    model_data = joblib.load(MODEL_PATH)
    ML_MODEL   = model_data['model']
    LE_GENDER  = model_data['gender_encoder']
    ML_CLASSES = model_data['classes']
    print(f"✅ ML Model loaded. Classes: {ML_CLASSES}")
except Exception as e:
    ML_MODEL   = None
    LE_GENDER  = None
    ML_CLASSES = []
    print(f"⚠️  Could not load ML model: {e}")


# ─────────────────────────────────────────────
#  HELPER
# ─────────────────────────────────────────────
def step_complete(required_keys):
    return all(k in session for k in required_keys)


# ─────────────────────────────────────────────
#  ML PREDICTION
# ─────────────────────────────────────────────
def classify_mental_health(normal_answers, anxiety_answers, depression_answers,
                            age, gender):
    """
    Uses the trained RandomForest model.

    Feature order (must match training):
      0  Sleep_Hours                     <- normal_answers[0]    (3-9)
      1  Social_Interaction_Score_0_10   <- normal_answers[1]    (0-10)
      2  Physical_Activity_Days_Per_Week <- normal_answers[2]    (0-7)
      3  Work_Study_Hours                <- normal_answers[3]    (4-12)
      4  Screen_Time_Hours               <- normal_answers[4]    (1-12)
      5  Stress_Level_1_10               <- anxiety_answers[0]   (1-10)
      6  Stress_Level_1_11               <- anxiety_answers[1]   (2-11)
      7  Caffeine_Intake_0_5             <- anxiety_answers[2]   (0-5)
      8  Alcohol_Consumption_0_5         <- anxiety_answers[3]   (0-5)
      9  Family_History_0_1              <- anxiety_answers[4]   (0 or 1)
     10  Depression_Score_0_27           <- depression_answers[0] (0-27)
     11  Therapy_History_0_1             <- depression_answers[1] (0 or 1)
     12  Age                             <- login page
     13  Gender_enc                      <- login page (Female=0, Male=1, Other=2)
    """
    if ML_MODEL is None:
        return _fallback_classify(normal_answers, anxiety_answers, depression_answers)

    try:
        gender_map = {'Female': 0, 'Male': 1, 'Other': 2,
                      'Non-binary': 2, 'Prefer not to say': 2}
        gender_enc = gender_map.get(gender, 2)

        features = [
            float(normal_answers[0]),
            float(normal_answers[1]),
            float(normal_answers[2]),
            float(normal_answers[3]),
            float(normal_answers[4]),
            float(anxiety_answers[0]),
            float(anxiety_answers[1]),
            float(anxiety_answers[2]),
            float(anxiety_answers[3]),
            float(anxiety_answers[4]),
            float(depression_answers[0]),
            float(depression_answers[1]),
            float(age),
            float(gender_enc),
        ]

        prediction = ML_MODEL.predict([features])[0]
        return prediction

    except Exception as e:
        print(f"Prediction error: {e}")
        return _fallback_classify(normal_answers, anxiety_answers, depression_answers)


def _fallback_classify(normal_answers, anxiety_answers, depression_answers):
    anxiety_score    = sum(int(a) for a in anxiety_answers[:2])
    depression_score = int(depression_answers[0]) if depression_answers else 0
    if depression_score >= 18:
        return "Depression"
    elif anxiety_score >= 14:
        return "Anxiety"
    else:
        return "No Condition"


# ─────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def welcome():
    session.clear()
    return render_template('welcome.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        session['name']   = request.form.get('name', '').strip()
        session['age']    = request.form.get('age', '').strip()
        session['gender'] = request.form.get('gender', '').strip()
        if not session['name']:
            return render_template('login.html', error="Please enter your name.")
        return redirect(url_for('user_welcome'))
    return render_template('login.html')


@app.route('/user-welcome')
def user_welcome():
    if not step_complete(['name']):
        return redirect(url_for('welcome'))
    return render_template('user_welcome.html',
                           name=session['name'],
                           gender=session.get('gender', 'Male'))


@app.route('/normal-questions', methods=['GET', 'POST'])
def normal_questions():
    if not step_complete(['name']):
        return redirect(url_for('welcome'))
    if request.method == 'POST':
        answers = [
            request.form.get('q1', '6'),
            request.form.get('q2', '5'),
            request.form.get('q3', '3'),
            request.form.get('q4', '8'),
            request.form.get('q5', '6'),
        ]
        session['normal_answers'] = answers
        return redirect(url_for('anxiety_questions'))
    return render_template('normal_questions.html')


@app.route('/anxiety-questions', methods=['GET', 'POST'])
def anxiety_questions():
    if not step_complete(['name', 'normal_answers']):
        return redirect(url_for('welcome'))
    if request.method == 'POST':
        answers = [request.form.get(f'q{i}', '0') for i in range(1, 8)]
        session['anxiety_answers'] = answers
        return redirect(url_for('depression_questions'))
    return render_template('anxiety_questions.html')


@app.route('/depression-questions', methods=['GET', 'POST'])
def depression_questions():
    if not step_complete(['name', 'normal_answers', 'anxiety_answers']):
        return redirect(url_for('welcome'))
    if request.method == 'POST':
        answers = [request.form.get(f'q{i}', '0') for i in range(1, 10)]
        session['depression_answers'] = answers
        return redirect(url_for('result'))
    return render_template('depression_questions.html')


@app.route('/result')
def result():
    required = ['name', 'normal_answers', 'anxiety_answers', 'depression_answers']
    if not step_complete(required):
        return redirect(url_for('welcome'))

    classification = classify_mental_health(
        session['normal_answers'],
        session['anxiety_answers'],
        session['depression_answers'],
        session.get('age', '25'),
        session.get('gender', 'Other')
    )
    session['classification'] = classification

    import random as _random

    # ── Result page (page 6) — coordinated with classification, never repeat ──
    result_statements = {
        "No Condition": [
            "hey {name} — we looked into you and honestly? you're doing beautifully 🌿 your mind is in a good place and that's not luck, that's you taking care of yourself 🤍",
            "okay so {name} — turns out you're actually alright 😊 like genuinely, your mental space feels settled and warm and we just want you to know that's worth celebrating 🌼",
            "we peeked into how you've been feeling {name} and it looks like you're carrying yourself really well 💛 there's a steadiness in you that's honestly lovely to see 🍃",
            "you know what {name}? your mind feels balanced right now 🌻 not perfect, but genuinely okay — and okay is actually really, really good 🤍",
            "the results are in {name} and we're smiling because you're doing well 🌸 your inner world feels calm and that calm? it came from you 💫",
            "turns out {name} — you're in a good place 🌿 mentally, emotionally — there's a quiet okayness in you right now and we hope you can feel it too 💛",
            "your mind checked out pretty healthy {name} 🌼 we see someone who's been showing up for themselves and it shows, it really does 🤍",
            "we went looking for what's going on inside you {name} and found something genuinely peaceful 🍃 you're okay. more than okay. you're good 🌸",
        ],
        "Anxiety": [
            "hey {name} — we see what's been going on in that head of yours 🌊 all that noise, the overthinking, the constant worry — it makes sense you're feeling this way, and you're not alone in it 💙",
            "so here's what we found {name} — your mind has been working really hard lately 😰 too hard. anxiety has a way of making everything feel urgent and heavy and we just want you to breathe for a second 🌿",
            "we looked at your answers {name} and we felt it — the anxious hum that doesn't really go away 🌊 it's exhausting carrying that kind of mental noise and we want you to know we see it 💙",
            "{name}, your mind is clearly going through a lot right now 🌊 the worry, the what-ifs, the tension — it's all real and it's all valid and you don't have to keep pushing through it alone 🌸",
            "the results say anxiety {name} but what we really see is someone who cares so deeply that their mind never gets to rest 💙 that's not a flaw — it's just something that needs a little gentleness right now 🌿",
            "we can feel the restlessness in your answers {name} 🌊 like your brain is always running, always scanning for what might go wrong — and we just want to sit with you in that for a moment 💙",
            "anxiety is showing up strongly for you right now {name} 😰 and we know how exhausting it is to feel on edge even when nothing is visibly wrong — you're not overthinking, you're overwhelmed 🌿",
            "your inner world has been a bit stormy lately {name} 🌊 and we see you trying to hold it together — you've been doing that quietly for a while now and it's okay to finally let someone see that 💙",
        ],
        "Depression": [
            "hey {name} — we see you 🌙 and we mean that. the heaviness, the quiet, the way things have lost a bit of their colour — we see all of it and we're not going anywhere 💜",
            "the answers you gave us {name} — they tell us you've been carrying something really heavy for a while now 🌙 and we just want you to know that the weight you're feeling is real, and so is our care for you 💜",
            "{name}, what you're going through has a name and it's depression 🌙 and that's not a weakness or a failing — it's your mind and heart asking for help in the only way they know how 💜",
            "we went through your answers {name} and felt the weight in them 🌙 the tiredness, the emptiness, the way joy feels a little far away right now — we see it all and we're right here with you 💜",
            "depression is real {name} and so is everything you've been feeling 🌙 the low energy, the disconnection, the quiet sadness — none of it is in your head and none of it makes you broken 💜",
            "something in your answers told us {name} that you've been in a really hard place lately 🌙 like the world feels muted and you're moving through it in slow motion — we see you in there 💜",
            "the results reflect what your heart has probably known for a while {name} 🌙 that you're not quite okay right now — and that's allowed. you're allowed to not be okay. and you're allowed to be helped 💜",
            "we hear you {name} — even through the answers, even through the screen 🌙 the sadness and the quiet and the way things feel heavy — it came through and we want you to know someone sees it 💜",
        ],
        "Stress": [
            "okay {name} — your stress levels are really high right now 🧊 like your system is running on overdrive and has been for a while — we can feel the tension in your answers and we just want you to stop for a second 🍃",
            "we looked at your answers {name} and honestly? you've been doing way too much 🧊 your stress is speaking loudly and we really need you to hear it — you can't keep going at this pace without cost 🌿",
            "{name} — the results are clear and they're telling us you're stretched really thin right now 🧊 the pressure you're carrying is real and heavy and it's okay to admit that it's too much 🍃",
            "your stress is very high {name} 🧊 and we know how that feels — like everything is urgent, nothing is ever done, and rest feels like something you haven't earned yet — but you have. you really have 🌿",
            "we see a lot of tension in your answers {name} 🧊 the kind that builds up quietly over time until your whole body feels tight — you've been holding so much and we just want you to exhale 🍃",
            "stress is taking up a lot of space in your life right now {name} 🧊 and we know you probably already knew that — but we want to say it out loud: you deserve rest and you deserve to feel lighter than this 🌿",
            "you've been running on stress fumes for a while {name} 🧊 and your answers made that really clear — your mind and body are waving flags and we're asking you to please, please listen to them 🍃",
            "the pressure you've been under is real and significant {name} 🧊 and we see someone who keeps pushing through it without stopping — you're strong, yes, but strength also means knowing when to put things down 🌿",
        ],
        "Anxiety+Depression": [
            "hey {name} — your results show something that's really important for us to say gently: you seem to be dealing with both anxiety and depression right now 💜 that's two very heavy things at once and the fact that you're still here, still trying — that means everything 🌙",
            "{name}, we see both the restlessness and the heaviness in you right now 💜 anxiety keeping your mind racing while depression pulls the joy out — it's an exhausting combination and you've been carrying it so quietly 🌙",
            "the results are telling us {name} that your mind has been fighting on two fronts 💜 the anxious thoughts and the deep tiredness — both at once — and we just want to hold space for how hard that actually is 🌙",
            "we hear both things in your answers {name} — the worry that won't quiet down and the sadness that won't lift 💜 anxiety and depression together is a heavy, heavy load and you deserve so much gentleness right now 🌙",
            "{name} — carrying anxiety and depression at the same time is like being exhausted and unable to rest simultaneously 💜 it's confusing and painful and real — and we see all of it in you and we're not looking away 🌙",
            "your results show us {name} that there's a storm happening inside you right now 💜 the anxious mind, the heavy heart — both together — and we just want to sit right next to you in the middle of it 🌙",
            "both anxiety and depression are showing up for you {name} 💜 and we know that means some days feel impossibly hard in ways that are difficult to explain — you're not being dramatic. you're dealing with two real things at once 🌙",
            "we see a really complex inner world in your answers {name} 💜 the worry and the weight living side by side — and we want you to know that needing help with this isn't weakness, it's wisdom 🌙",
        ],
    }

    # ── Suggestions pool — large so they vary every visit ──
    suggestions_pool = {
        "No Condition": [
            "keep doing whatever you've been doing — it's clearly working for you 🌿",
            "maybe journal once in a while, not to fix anything, just to stay in touch with yourself",
            "protect your peace — you've found something good, don't let the world slowly chip away at it",
            "check in with the people you love. good mental health is also about connection 🤍",
            "sleep well, move your body, eat something warm — the basics matter more than we admit",
            "celebrate small wins, they add up to a life you actually enjoy living 🌼",
            "it's okay to set limits on things and people that drain you — even good people sometimes",
            "being well doesn't mean life is perfect, it means you're coping with it gracefully",
        ],
        "Anxiety": [
            "when thoughts spiral, try naming 5 things you can see right now — it really does help 🌿",
            "slow your breathing down — 4 counts in, hold 4, out 6. your nervous system will follow",
            "write the worries down. sometimes getting them out of your head and onto paper shrinks them",
            "reduce caffeine gently if you can — it amplifies the physical feelings of anxiety",
            "move your body, even just a walk — it burns off the adrenaline that anxiety builds up",
            "talk to someone you trust about what's going on inside. you don't have to carry it silently",
            "you don't have to solve everything today — pick one small thing and let the rest wait",
            "sleep is anxiety's worst enemy. protect your wind-down routine like it matters — because it does",
            "if it feels like too much too often, speaking to a therapist isn't giving up, it's levelling up",
            "you're allowed to say no to things that overwhelm you. that's not weakness, that's wisdom",
        ],
        "Depression": [
            "try for one small thing today — not a to-do list, just one thing that's just for you",
            "sunlight and movement are genuinely medicine. even 10 minutes outside can shift something",
            "eat something, even when you don't want to. your brain needs fuel to fight this",
            "reach out to one person — you don't have to explain everything, just don't disappear",
            "therapy really does help. it's not admitting defeat, it's choosing yourself",
            "some days survival is the win. that counts. you don't have to be thriving to matter",
            "be so gentle with yourself right now — like you would be with someone you love deeply",
            "write down three things, however small, that exist in the world that you like",
            "depression steals motivation before reward. do the thing anyway, the feeling comes after",
            "you don't have to feel better to start — you just have to start, even tiny",
        ],
        "Stress": [
            "write down everything on your plate and then cross off whatever isn't truly urgent",
            "your body holds stress — stretch, walk, move it out however feels right to you",
            "protect at least 20 minutes a day that belong only to you — no tasks, no phone",
            "talk to someone about what's overwhelming you. saying it out loud takes some of its power",
            "sleep deprivation makes stress 10x harder. sleep is not laziness, it's maintenance",
            "you're allowed to delegate things. you don't have to do everything yourself",
            "notice where you're holding tension in your body and consciously release it",
            "one task at a time. multitasking is a myth and it's burning you out",
            "when did you last laugh? find that — a show, a friend, a silly video — you need it",
            "the mental load is real. it's okay to ask for help carrying it",
        ],
        "Anxiety+Depression": [
            "be extra soft with yourself right now — you're dealing with more than most people see",
            "professional support isn't a last resort, it's an act of self-love — consider reaching out",
            "small routines help anchor you when everything feels unsteady — even just morning tea",
            "you don't have to heal both things at once. take it one breath, one hour, one day",
            "move gently — walks, stretching, anything that gets you out of your head and into your body",
            "sleep and food are non-negotiables right now. treat them like medicine",
            "write out what you're feeling — not to fix it, just to witness yourself",
            "let someone in. you don't have to share everything, just let someone know you're not okay",
            "celebrate ridiculously small things. got out of bed? incredible. ate something? amazing.",
            "therapy that combines both anxiety and depression (like CBT) can feel like finally being heard",
        ],
    }

    import random as _r

    # ── Never-repeat result statement selection ──
    import random as _rr
    all_r_stmts = result_statements.get(classification, result_statements["No Condition"])
    if classification not in _global_used['result']:
        _global_used['result'][classification] = []
    avail_r = [s for s in all_r_stmts if s not in _global_used['result'][classification]]
    if not avail_r:
        _global_used['result'][classification] = []
        avail_r = list(all_r_stmts)
    stmt_raw = _rr.choice(avail_r)
    stmt = stmt_raw.replace('{name}', session.get('name', ''))
    _global_used['result'][classification].append(stmt_raw)

    # ── Never-repeat suggestions (global, never wiped) ──
    pool = suggestions_pool.get(classification, suggestions_pool["No Condition"])
    if classification not in _global_used['suggestions']:
        _global_used['suggestions'][classification] = []
    avail_suggs = [s for s in pool if s not in _global_used['suggestions'][classification]]
    if len(avail_suggs) < 4:
        _global_used['suggestions'][classification] = []
        avail_suggs = list(pool)
    sugg = _r.sample(avail_suggs, min(4, len(avail_suggs)))
    _global_used['suggestions'][classification].extend(sugg)

    return render_template('result.html',
                           name=session['name'],
                           classification=classification,
                           result_statement=stmt,
                           suggestions=sugg,
                           gender=session.get('gender', 'Male'))



@app.route('/mood-checkin')
def mood_checkin():
    required = ['name', 'classification']
    if not step_complete(required):
        return redirect(url_for('welcome'))
    return render_template('mood_checkin.html',
                           name=session['name'],
                           gender=session.get('gender', 'Male'))


@app.route('/ending')
def ending():
    required = ['name', 'classification', 'normal_answers', 'anxiety_answers', 'depression_answers']
    if not step_complete(required):
        return redirect(url_for('welcome'))

    # ── Ending page (page 7) — deeply personal closing warmth, never repeat ──
    import random as _re
    warm_statements = {
        "No Condition": [
            "before you go {name} — i just want to say, the way you've been taking care of yourself quietly and without making a fuss about it? that's one of the most beautiful things a person can do 🌿 keep going exactly like this 🤍",
            "you walked into this {name} and walked out okay — actually okay, not just saying it 🌸 that's rare and real and worth holding onto. we're genuinely proud of you 💛",
            "leaving this little check-in knowing you're well {name} — honestly that's the best possible outcome 🌻 you brought a warm, balanced energy to every answer and it showed 🍃",
            "take care of that peace {name} 💫 the kind of okay you're feeling right now — protect it, nurture it, don't let the world casually chip away at it. you've worked for this 🌼",
            "there's something quietly beautiful about someone who's genuinely fine {name} 🌿 and you are — not performatively fine, actually fine. hold that gently and let it carry you 🤍",
            "go back into the world knowing this {name} — you're in a good place, mentally and emotionally 🌸 that's not nothing. in fact that's everything. don't forget to check in with yourself like this again 💛",
            "i hope you leave here feeling seen {name} 🌼 because we really looked at you today — and what we saw was someone steady, grounded, and genuinely okay 🍃 that's a gift 🤍",
            "the world needs more people like you {name} 🌻 people who are quietly, genuinely okay — who take care of themselves without drama or fanfare. keep being that person 💫",
            "you came here asking how you really are {name} and the answer is — really good 🌿 sit with that for a while. let yourself feel good about feeling good 🌸",
            "take this with you {name} — you're okay, you're whole, you're enough 🍃 and the fact that you even checked in on yourself today shows just how much you care about your own wellbeing 💛",
        ],
        "Anxiety": [
            "before you go {name} — i just want to sit here with you for one more second 🌊 the anxiety is real, i know. but so is your strength. so is your warmth. so is the fact that you're still here, still showing up 💙",
            "you answered every question honestly {name} and that takes courage when anxiety is loud 🌿 i hope you leave here feeling a little less alone in it — because you really, really are not alone 💙",
            "the worry in you runs deep {name} and i understand why 🌊 you feel things so intensely and your heart is always working so hard — just remember to let it rest sometimes too 🍃",
            "anxiety has this cruel way of making you feel like something is always wrong {name} 💙 but i looked at you today and i saw someone capable and caring and real — hold onto that version of yourself 🌸",
            "leaving here today {name}, i hope something in you softens just a little 🌊 the tension you carry, the vigilance, the what-ifs — they're allowed to rest for a while. you're safe right now 💙",
            "you've been so brave just by answering honestly {name} 🌿 most people don't. you looked at yourself clearly and that's the first step to feeling lighter — and i believe lighter is coming for you 💙",
            "i want you to know something {name} — your sensitivity, your worry, your deep-feeling heart 🌊 these aren't your flaws. they're your depth. and depth, when cared for, becomes your greatest strength 💙",
            "go gently {name} 🌸 the anxiety doesn't define you, it's just something you're going through right now — and going through things is exactly what brave, feeling people do 💙",
            "the storm in your head isn't the whole of you {name} 🌊 it's just the loudest part right now. underneath it is someone warm and worthy of so much peace — please go find some 💙",
            "take a breath {name} 🍃 a real one. you've been holding so much tension for so long — let a little of it go today. just a little. that's enough. you're enough 💙",
        ],
        "Depression": [
            "before you go {name} — i need you to hear this 🌙 the fact that you came here, answered these questions, showed up for yourself even a little — that matters more than you know 💜",
            "i know things feel heavy {name} and i'm not going to pretend they don't 🌙 but i want you to carry one thing with you — you are loved, you are worth it, and this heaviness is not your forever 💜",
            "the world might feel a little muted right now {name} 🌙 a little greyer than it used to be — but grey skies don't mean the light is gone. it's still there. and so are you 💜",
            "you did something really brave today {name} 💜 you looked inward honestly — even when inward feels like a hard place to look. that kind of courage is quiet and real and i see it in you 🌙",
            "take this with you {name} — you matter 💜 not because of what you do or how you cope or how well you're managing — just because you exist and you are here and the world is better for it 🌙",
            "depression makes everything feel permanent {name} 🌙 the sadness, the tiredness, the distance from joy — but none of it is permanent. and on the days it feels like it is, please reach out to someone 💜",
            "i wish i could wrap this in something warmer {name} 💜 but all i can offer is this — you are not alone in this. not even a little bit. there are people and places made exactly for this kind of pain 🌙",
            "you are so much more than the way you've been feeling {name} 🌙 depression narrows your view of yourself but the real you — full, worthy, lovable — is still there waiting quietly 💜",
            "go be soft with yourself today {name} 💜 not productive, not better, not fixed — just soft. make some tea. sit somewhere warm. let yourself exist without having to earn it 🌙",
            "the version of you that laughs easily and feels light {name} 🌙 — they're still in there. resting. waiting. and one day, maybe sooner than you think, they'll come back. hold on for that 💜",
        ],
        "Stress": [
            "before you go {name} — please just breathe for one moment 🧊 actually breathe. you've been going so hard for so long and your body is asking you so kindly to just stop, even briefly 🍃",
            "you've been carrying so much {name} 🌿 and i know you probably feel like you can't put any of it down right now — but something has to give eventually. let it be by your choice, not your breaking point 🧊",
            "take this with you {name} 🍃 rest is not a luxury, it's maintenance. and you — wonderful, hardworking, stretched-thin you — you need it and you deserve it without guilt 🌿",
            "the world will not fall apart if you rest {name} 🧊 i know it feels like it might. stress tells you that lie constantly. but it's just a lie — and you don't have to keep believing it 🍃",
            "you've been so strong for so long {name} 🌿 and strength is beautiful, it really is — but even the strongest people need to set things down sometimes. this is your permission slip 🧊",
            "leaving here today {name}, i hope you make one promise to yourself 🍃 just one — to do something today that is purely for you. not productive. not for anyone else. just for you 🌿",
            "the stress you've been living in {name} has become so normal you might not even feel how heavy it is anymore 🧊 but we felt it in your answers — and we're asking you, gently but seriously, to please slow down 🍃",
            "you matter more than your productivity {name} 🌿 more than your output, your to-do list, your obligations — YOU matter, the person, not just the function you perform. please remember that 🧊",
            "go home and do nothing for a little while {name} 🍃 genuinely nothing. not catching up, not planning, not optimising — just existing. you've earned that more than you know 🌿",
            "i see someone who gives so much of themselves {name} 🧊 to work, to others, to obligations — and i just want to ask, gently: who's giving back to you? start there 🍃",
        ],
        "Anxiety+Depression": [
            "before you go {name} — i want to say something important 💜 carrying anxiety and depression at the same time is one of the hardest things a person can silently go through — and you're doing it. every single day. that's not small 🌙",
            "you showed up today {name} 💜 with everything you're carrying — the anxious thoughts, the heavy heart — you still showed up. that's the kind of quiet courage that doesn't get enough credit 🌙",
            "i see both things in you {name} 🌙 the restlessness and the exhaustion living side by side — it's such a painful combination and i want you to know, genuinely, that you deserve help and you deserve rest 💜",
            "take this with you {name} 💜 you are not too much. you are not beyond help. you are not permanently broken. you are someone going through something really hard — and hard things can change 🌙",
            "the fact that you're still here {name} 🌙 still curious enough about yourself to take this, still brave enough to see your own answers — that tells me something important. there's still a part of you that believes things can get better 💜",
            "i wish i could sit across from you right now {name} 💜 make you tea, say nothing for a while, just be there — because that's what you deserve. someone who just stays. please find that person in your life 🌙",
            "anxiety and depression together can make you feel like you're both too much and completely invisible {name} 🌙 but i see you clearly — and what i see is someone tender and deep and very much worth caring for 💜",
            "you've been managing two very loud, very heavy things mostly in silence {name} 💜 and i want you to know — it's okay to let that silence break. it's okay to say you're not okay. to someone real, who can hold it 🌙",
            "go softly {name} 🌙 with yourself, with your expectations, with how much you demand from yourself each day — you are in a hard season and hard seasons deserve tender hearts, not harsh ones 💜",
            "you are loved {name} 💜 even when depression convinces you otherwise and anxiety whispers you're too much — underneath all of that is a person who is genuinely, deeply worthy of love and peace 🌙",
        ],
    }

    # Assign session vars FIRST before using classification
    name           = session["name"]
    gender         = session.get("gender", "Male")
    classification = session['classification']

    # Never-repeat selection (global, never wiped)
    all_warm = warm_statements.get(classification, warm_statements["No Condition"])
    if classification not in _global_used['warm']:
        _global_used['warm'][classification] = []
    available_warm = [s for s in all_warm if s not in _global_used['warm'][classification]]
    if not available_warm:
        _global_used['warm'][classification] = []
        available_warm = list(all_warm)
    quote_raw = _re.choice(available_warm)
    quote = quote_raw.replace('{name}', name)
    _global_used['warm'][classification].append(quote_raw)

    normal_labels = [
        "Average sleep hours per night",
        "Social interaction score (0-10)",
        "Physical activity days per week",
        "Work / study hours per day",
        "Screen time hours per day",
    ]
    anxiety_labels = [
        "Stress level (1-10 scale)",
        "Stress level (1-11 scale)",
        "Caffeine intake (0-5 scale)",
        "Alcohol consumption (0-5 scale)",
        "Family history of mental illness",
    ]
    depression_labels = [
        "Depression score (0-27 scale)",
        "Previous therapy history",
        "Feeling hopeless or empty",
        "Difficulty concentrating",
        "Feeling worthless or guilty",
    ]

    summary = {
        "General Wellbeing": list(zip(normal_labels,     session['normal_answers'])),
        "Anxiety":           list(zip(anxiety_labels,    session['anxiety_answers'])),
        "Mood & Depression": list(zip(depression_labels, session['depression_answers'])),
    }

    # Preserve used-statement tracking across sessions
    _keep_used_r  = session.get('used_result_stmts', {})
    _keep_used_w  = session.get('used_warm', {})
    _keep_used_s  = session.get('used_suggestions', {})
    session.clear()
    session['used_result_stmts'] = _keep_used_r
    session['used_warm']         = _keep_used_w
    session['used_suggestions']  = _keep_used_s
    session['used_card']         = session.get('used_card', {})

    # Card suggestions pool — never-repeat, personal
    import random as _rc
    card_pool = {
        "No Condition": [
            "protect your peace like it's your most precious thing — because it is 🌿",
            "check in with yourself like this once in a while. you're worth that quiet moment 🌸",
            "your calm is contagious — share it with the people around you 💛",
            "keep nurturing what's working. small good habits are the roots of a beautiful life 🌻",
            "you're allowed to feel good and not wait for something to go wrong 🍃",
            "rest before you're exhausted. celebrate before you've earned it. that's self love 🤍",
            "the steadiness in you? don't take it for granted — tend to it gently 🌼",
            "being genuinely okay is a gift. share some of that warmth with someone today 💫",
        ],
        "Anxiety": [
            "when the spiral starts — name 5 things you can touch. come back to right now 🌿",
            "your anxiety is loud but it is not the truth. you are safe more than you know 💙",
            "breathe out longer than you breathe in — your nervous system will follow 🍃",
            "you don't have to solve everything tonight. tomorrow is patient 🌊",
            "the worry means you care. now let yourself rest without it being a problem 💙",
            "one thing at a time. just one. the rest can wait, i promise 🌸",
            "your feelings are valid — and they also don't have to run the show 🌿",
            "gentle movement, warm drink, one kind thought about yourself — start there 💙",
        ],
        "Depression": [
            "one small thing today. just one. that's your whole goal 🌙",
            "you don't have to feel better to be worthy of care — right now, as you are 💜",
            "sunlight, even briefly. your brain is asking for it even when you're not 🌸",
            "reaching out is not a burden — it's a gift you give someone who loves you 💜",
            "the fog isn't permanent. you've had lighter days before and you will again 🌿",
            "be as gentle with yourself today as you would be with someone you adore 🌙",
            "eating something counts. drinking water counts. existing counts. all of it counts 💜",
            "you are not your worst days. you are also your quiet, trying, surviving days 🍂",
        ],
        "Stress": [
            "put one thing down today. just one. notice how the world doesn't end 🍃",
            "your worth is not your output. say it again until you believe it 🌿",
            "schedule rest the way you schedule work — with that same seriousness 🧊",
            "the urgent feeling is a feeling, not a fact. most things can wait 💛",
            "who is filling your cup? if the answer is no one — start with yourself 🌸",
            "do one thing today that has nothing to do with being productive 🍃",
            "your body is carrying your stress. be kind to it today — it's working hard 🌿",
            "slow down before your body makes you. rest is not quitting 🧊",
        ],
        "Anxiety+Depression": [
            "you are allowed to need more support than average. that's not weakness 💜",
            "one hour at a time if a day is too much. one moment if an hour is too much 🌙",
            "healing isn't linear and it isn't a performance — it just is what it is 💙",
            "you deserve someone in your corner. please let someone in 🌸",
            "the part of you that's still trying? hold onto them. they know something 💜",
            "soft music, dim lights, no demands on yourself — that's enough for today 🌙",
            "you are carrying a lot. it's okay to set some of it down, even briefly 💙",
            "being kind to yourself isn't indulgence — it's medicine right now 🌿",
        ],
    }

    if classification not in _global_used['card']:
        _global_used['card'][classification] = []
    _card_pool_class = card_pool.get(classification, card_pool["No Condition"])
    avail_card = [s for s in _card_pool_class if s not in _global_used['card'][classification]]
    if not avail_card:
        _global_used['card'][classification] = []
        avail_card = list(_card_pool_class)
    card_suggestion = _rc.choice(avail_card)
    _global_used['card'][classification].append(card_suggestion)

    # Age from session
    age = session.get('age', '')

    return render_template('ending.html',
                           name=name,
                           classification=classification,
                           quote=quote,
                           summary=summary,
                           gender=gender,
                           age=age,
                           card_suggestion=card_suggestion)


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
