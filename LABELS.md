# Labels

Each example is one borrower's reply to an EMI reminder, as text. It gets
exactly one of these eight labels.

| Label | The borrower is saying | Examples |
| --- | --- | --- |
| `promise_to_pay` | They will pay, by a stated time or event (today, a date, after salary), including the rest of a part payment | "Kal tak pay kar dunga", "Salary vandhadhum kattiduren", "send the link, paying now" |
| `already_paid` | The EMI is already paid, including "paid but it still shows due" | "Already paid sir, check pannunga", "Maine kal hi bhar diya" |
| `financial_hardship` | They cannot pay now (no money, lost job, medical costs) and give no firm date, or ask for more time | "Abhi paise nahi hai", "Velai poiduchu, konjam time kudunga" |
| `refuses_to_pay` | They will not pay, without saying the loan or amount is wrong | "I won't pay, do what you want", "Nahi bharunga" |
| `dispute` | The amount, charges or loan are wrong, or the loan is not theirs although they are the person called | "Ye penalty galat hai", "Indha loan naan edukkave illa" |
| `wrong_person` | They are not the borrower, or this is the wrong number | "Wrong number", "Main Rahul nahi hoon", "Avar ippo inga illa" |
| `call_back_later` | They cannot talk now and give no other content | "Driving, call later", "Meeting la irukken" |
| `asks_for_details` | They ask for information: amount, due date, how to pay, which loan, a receipt | "Kitna due hai?", "Evlo kattanum?" |

## When a reply fits more than one label

Use the first label in this list that applies:

1. `wrong_person`
2. `dispute`
3. `already_paid`
4. `promise_to_pay`
5. `refuses_to_pay`
6. `financial_hardship`
7. `asks_for_details`
8. `call_back_later`

So "No money now, but I'll pay on the 10th" is `promise_to_pay` (a firm date
wins over hardship), "Send the link, I'll pay now" is `promise_to_pay`, and
"Busy now, no money anyway" is `financial_hardship`.

## Out of scope for version 1

Greetings with nothing else ("hello?"), silence, noise and replies in Tamil
or Devanagari script. The agent should treat a low-confidence prediction as
unclear and ask again.

## Languages

`en` (English), `hinglish` (Hindi and English in Latin letters) and
`tanglish` (Tamil and English in Latin letters), written the way people
type or the way speech-to-text writes them: loose spelling, little
punctuation, mixed words.
