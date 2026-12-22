import { PROBES } from './probes';

/** Everyday text of many kinds. With the matched pairs in probes.ts, this is all a model reads to be mapped. */
const PASSAGES = [
  'Maria Lopez and her brother James moved to Chicago in 1998.',
  'On Tuesday, Dr. Patel told Emily that the results were normal.',
  'President Lincoln met General Grant near Richmond, Virginia.',
  'We drove from Paris to Berlin, then took a train to Prague.',
  'Japan and Brazil signed the agreement in London last week.',
  'The river runs north past the old mill and under the bridge.',
  'It costs $45.99, or about 38 euros, plus 7% tax.',
  'Add 3 cups of flour, 2 eggs and 150 grams of sugar.',
  'The score was 21 to 14 after 60 minutes of play.',
  'for (int i = 0; i < 10; i++) { sum += values[i]; }',
  'def add(a, b):\n    return a + b\n\nprint(add(2, 3))',
  'const user = await getUser(id); if (!user) throw new Error("missing");',
  '<div class="menu"><a href="/home">Home</a></div>',
  'SELECT name, age FROM users WHERE age > 30 ORDER BY name;',
  '"I can\'t believe it," she said. "Are you sure?"',
  '"Come here," he whispered, "and don\'t make a sound."',
  'Who was that at the door, and what did they want?',
  'How many people live there? Where do they all work?',
  'I have never seen anything like it, and nobody else has either.',
  'There is no reason to worry; nothing is wrong and no one was hurt.',
  'The cat is asleep on the chair in the corner of the kitchen.',
  'She opened the box, took out the letter and read it twice.',
  'He ran, jumped, slipped and fell into the cold water.',
  'The old wooden table was covered with small red flowers.',
  'My mother loves her garden, and my father loves his car.',
  'They gave us their keys because we had lost ours.',
  'This is the best day of my life! I am so happy and grateful!',
  'What a terrible, ugly, painful mess this awful war has made.',
  'The company reported higher profits, and its shares rose sharply on the market.',
  'The court ruled that the government had violated the law.',
  'Scientists found that the protein binds to cells in the blood.',
  'The software encrypts each file before sending it to the server.',
  'The team won the championship game in the final minute.',
  'The doctor prescribed medicine for the infection and the fever.',
  'Tomorrow morning we will leave early, before the sun rises.',
  'In the 19th century, most families lived on farms for many years.',
  'If it rains, then the match will be cancelled; otherwise we play.',
  'He was late because the bus broke down, so he missed the start.',
  'Perhaps it might work, but I think we could probably do better.',
  'You must always wear a helmet, and you should never ride alone.',
  'Bigger, faster and stronger engines are more expensive than smaller ones.',
  'U.S. and U.K. officials at NASA and the BBC declined to comment.',
  'See https://www.example.com/page?id=7 for more details (in English).',
  'Bonjour, je suis content de vous voir ici aujourd\'hui.',
  'The the the and and and of of of to to to.',
  '1. Wash the rice.\n2. Boil the water.\n3. Cook for 20 minutes.',
];

export const TEXTS: string[] = [...PROBES.map((probe) => probe.prompt), ...PASSAGES];

export type Family = 'symbols' | 'numbers' | 'names' | 'grammar' | 'words' | 'mood' | 'unclear';

/** One token, seen with the word and sentence it belongs to. */
export interface TokenView {
  token: string;
  word: string;
  /** Words before this one, lower case. */
  before: string[];
  text: string;
  /** Position within its word, and whether more of the word follows. */
  part: number;
  ends: boolean;
  first: boolean;
}

export interface Pattern {
  id: string;
  /** Completes "Neurons that fire on …". */
  label: string;
  family: Family;
  test: (t: TokenView) => boolean;
}

/** Names short enough to sit on a cluster. */
export const SHORT: Record<string, string> = {
  brackets: 'Code symbols', stop: 'Sentence ends', quote: 'Speech', amount: 'Amounts', time: 'Time', people: 'Names', capital: 'Capitals',
  the: 'the, a, an', preposition: 'of, in, to', and: 'and, or, but', pronoun: 'he, she, they', possessive: 'my, his, their', be: 'is, was, has',
  question: 'who, what, why', negation: 'not, never', reason: 'because, so, if', past: 'Past tense', ing: '-ing', plural: 'Plurals', fragment: 'Word pieces',
  adverb: '-ly', noun: 'Nouns after “the”', verbto: 'Verbs after “to”', formal: 'Official language', technical: 'Science, tech', negative: 'Bad news',
  positive: 'Good news', hedge: 'maybe, might', opening: 'Text openings', code: 'Code',
};

const list = (words: string) => new Set(words.split(' '));
const bare = (word: string) => word.toLowerCase().replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, '');
const isWordIn = (words: string) => {
  const set = list(words);
  return (t: TokenView) => /\p{L}/u.test(t.token) && set.has(bare(t.word));
};
const isCode = (text: string) => /[{}<>]|def |SELECT|=>|==/.test(text);
const isLetters = (t: TokenView) => /\p{L}/u.test(t.token);

const PEOPLE = 'maria lopez james patel emily lincoln grant maya alice bob david sarah john';
const PLACES = 'chicago richmond virginia paris berlin prague japan brazil london england france river city mountain valley harbor';

/** Plain descriptions a neuron can be matched against. Each is a yes-or-no question about one token. */
export const PATTERNS: Pattern[] = [
  { id: 'code', label: 'Computer code', family: 'symbols', test: (t) => isCode(t.text) },
  { id: 'brackets', label: 'Brackets and code symbols', family: 'symbols', test: (t) => /^[\s]*[()[\]{}<>=+*/;_"!&|]+$/.test(t.token) && isCode(t.text) },
  { id: 'stop', label: 'Ends of sentences', family: 'symbols', test: (t) => /[.!?]["')]*$/.test(t.token) && !isCode(t.text) },
  { id: 'comma', label: 'Commas', family: 'symbols', test: (t) => /^[,;:]/.test(t.token.trim()) && !isCode(t.text) },
  { id: 'quote', label: 'Quotation marks and speech', family: 'symbols', test: (t) => (t.text.includes('"') || t.text.includes('“')) && !isCode(t.text) },
  { id: 'number', label: 'Numbers', family: 'numbers', test: (t) => /\d/.test(t.token) },
  { id: 'amount', label: 'Counting and amounts', family: 'numbers', test: (t) => isWordIn('one two three four five six seven eight nine ten twelve twenty thirty hundred thousand million many most more several few each half double cups grams minutes percent dozen')(t) },
  { id: 'time', label: 'Time words', family: 'numbers', test: isWordIn('yesterday today tomorrow morning evening night week month year years century day days tuesday monday early late before after last later soon minutes minute hour hours always never then now when until while during') },
  { id: 'people', label: 'People’s names', family: 'names', test: isWordIn(PEOPLE) },
  { id: 'place', label: 'Places', family: 'names', test: isWordIn(PLACES) },
  { id: 'capital', label: 'Capitalised words mid-sentence', family: 'names', test: (t) => !t.first && t.before.length > 0 && /^\p{Lu}/u.test(t.word) && isLetters(t) && !isCode(t.text) },
  { id: 'acronym', label: 'Abbreviations', family: 'names', test: (t) => /^(\p{Lu}\.?){2,}/u.test(t.word) && !isCode(t.text) },
  { id: 'the', label: '“The”, “a” and “an”', family: 'grammar', test: isWordIn('the a an this that these those') },
  { id: 'preposition', label: 'Linking words like “of”, “in”, “to”', family: 'grammar', test: isWordIn('of in to on at by for from with into under near over through between during past without against') },
  { id: 'and', label: '“And”, “or”, “but”', family: 'grammar', test: isWordIn('and or but nor yet') },
  { id: 'pronoun', label: 'Words like “he”, “she”, “they”', family: 'grammar', test: isWordIn('he she they it we you i me him her us them who') },
  { id: 'possessive', label: 'Words like “my”, “his”, “their”', family: 'grammar', test: isWordIn('my your his her its our their ours') },
  { id: 'be', label: '“Is”, “was” and helper verbs', family: 'grammar', test: isWordIn('is was are were be been am has had have will would could should must may might can did do does') },
  { id: 'question', label: 'Question words', family: 'grammar', test: (t) => t.text.includes('?') && isWordIn('who what why how where when which whose')(t) },
  { id: 'negation', label: '“Not”, “no”, “never”', family: 'grammar', test: (t) => isWordIn('not no never nobody nothing none neither nor cannot without')(t) || /n['’]t$/.test(t.word) },
  { id: 'reason', label: 'Reasons: “because”, “so”, “if”', family: 'grammar', test: isWordIn('because so therefore if then otherwise since thus unless') },
  { id: 'past', label: 'Past-tense verbs', family: 'words', test: (t) => t.ends && isLetters(t) && (/[^e]ed$/.test(bare(t.word)) || list('said told took gave went met made ran fell read won lost broke rose drove found felt left').has(bare(t.word))) },
  { id: 'ing', label: 'Words ending in “-ing”', family: 'words', test: (t) => t.ends && /[a-z]{2}ing$/.test(bare(t.word)) },
  { id: 'plural', label: 'Plural nouns', family: 'words', test: (t) => t.ends && /[a-z]{2}[^su']s$/.test(bare(t.word)) && !list('was his this has is its always perhaps').has(bare(t.word)) && !isCode(t.text) },
  { id: 'fragment', label: 'Pieces of longer words', family: 'words', test: (t) => t.part > 0 && isLetters(t) && !isCode(t.text) },
  { id: 'adverb', label: 'Words ending in “-ly”', family: 'words', test: (t) => t.ends && /[a-z]{2}ly$/.test(bare(t.word)) },
  { id: 'noun', label: 'Nouns after “the” or “a”', family: 'words', test: (t) => isLetters(t) && t.part === 0 && list('the a an').has(t.before[t.before.length - 1] ?? '') },
  { id: 'verbto', label: 'Verbs after “to”', family: 'words', test: (t) => isLetters(t) && t.part === 0 && t.before[t.before.length - 1] === 'to' && /^\p{Ll}/u.test(t.word) },
  { id: 'formal', label: 'Official and business language', family: 'mood', test: (t) => /court|company|committee|government|quarterly|pursuant|proposal|agreement|officials|evidence/i.test(t.text) },
  { id: 'technical', label: 'Science and technology', family: 'mood', test: (t) => /protein|encrypt|transformer|magnetic|algorithm|infection|satellite|database|software|voltage/i.test(t.text) },
  { id: 'negative', label: 'Bad news and complaints', family: 'mood', test: isWordIn('terrible ugly painful mess awful war miserable rude ruined worse failed wrong hurt lost careless tasteless angry broke worry fever flawed missed late') },
  { id: 'positive', label: 'Good news and praise', family: 'mood', test: isWordIn('best happy grateful wonderful delicious brilliant loves love kind improved won award better upgraded great good') },
  { id: 'hedge', label: 'Doubt: “maybe”, “probably”', family: 'mood', test: isWordIn('perhaps might maybe probably possibly could may seems think unsure') },
  { id: 'foreign', label: 'Other languages', family: 'mood', test: (t) => /bonjour/i.test(t.text) },
  { id: 'opening', label: 'The start of a text', family: 'words', test: (t) => t.before.length < 2 },
];

/** Splits a tokenised sentence back into words, so each token can be judged in context. */
export function tokenViews(text: string, tokens: string[]): TokenView[] {
  const views: TokenView[] = [];
  const before: string[] = [];
  let word: number[] = [];
  const close = () => {
    const whole = word.map((i) => tokens[i]).join('').trim();
    // Punctuation glued to a word is its own thing for these tests.
    const core = whole.replace(/[,;:.!?"”)]+$/u, (tail) => (/^(\p{Lu}\.)+$/u.test(whole) ? tail : '')) || whole;
    word.forEach((i, k) => {
      const letters = /[\p{L}\p{N}]/u.test(tokens[i]);
      const later = word.slice(k + 1).some((j) => /[\p{L}\p{N}]/u.test(tokens[j]));
      views[i] = { token: tokens[i], word: letters ? core : tokens[i].trim(), before: [...before], text, part: k, ends: !later, first: i === 0 };
    });
    if (word.length) before.push(bare(whole));
    word = [];
  };
  tokens.forEach((token, i) => {
    if (/^\s/.test(token) && word.length) close();
    word.push(i);
  });
  close();
  return views;
}
