import type { FeatureSpec, Probe } from './types';

export const FEATURES: FeatureSpec[] = [
  { id: 'positive-sentiment', label: 'Positive sentiment', description: 'Approval, praise, success, warmth' },
  { id: 'negative-sentiment', label: 'Negative sentiment', description: 'Complaint, failure, blame, aversion' },
  { id: 'question', label: 'Questions', description: 'Interrogative syntax and answer expectation' },
  { id: 'negation', label: 'Negation', description: 'Not, never, absence, contradiction' },
  { id: 'number', label: 'Numbers', description: 'Digits, counting, quantities, arithmetic' },
  { id: 'code', label: 'Code', description: 'Programming tokens, operators, indentation' },
  { id: 'person', label: 'People, names', description: 'Human names, roles, pronouns, social actors' },
  { id: 'place', label: 'Places', description: 'Locations, geography, spatial landmarks' },
  { id: 'time', label: 'Time', description: 'Tense, ordering, duration, temporal reference' },
  { id: 'causality', label: 'Causality', description: 'Because, therefore, causes and effects' },
  { id: 'certainty', label: 'Certainty', description: 'Definite claims and strong commitment' },
  { id: 'uncertainty', label: 'Uncertainty', description: 'Maybe, perhaps, hedges and doubt' },
  { id: 'formality', label: 'Formal tone', description: 'Institutional, precise, impersonal language' },
  { id: 'narrative', label: 'Action', description: 'Events, agents, motion, story continuation' },
  { id: 'technical', label: 'Technical terms', description: 'Scientific and engineering vocabulary' },
  { id: 'dialogue', label: 'Dialogue', description: 'Quoted speech and conversational turns' },
];

function p(id: string, feature: string, polarity: 1 | -1, group: string, prompt: string, target: string, hint: string): Probe {
  return { id, feature, polarity, group, prompt, target, hint };
}

export const PROBES: Probe[] = [
  p('pos-1', 'positive-sentiment', 1, 'sent-a', 'The meal was absolutely delicious and everyone felt', 'happy', 'positive completion'),
  p('pos-1n', 'positive-sentiment', -1, 'sent-a', 'The meal was completely tasteless and everyone felt', 'disappointed', 'negative matched completion'),
  p('pos-2', 'positive-sentiment', 1, 'sent-b', 'She won the award because her work was brilliant and', 'useful', 'success and praise'),
  p('pos-2n', 'positive-sentiment', -1, 'sent-b', 'She lost the award because her work was careless and', 'flawed', 'failure matched contrast'),
  p('neg-1', 'negative-sentiment', 1, 'sent-c', 'The trip became miserable after the hotel lost our', 'bags', 'adverse event'),
  p('neg-1n', 'negative-sentiment', -1, 'sent-c', 'The trip became wonderful after the hotel upgraded our', 'room', 'positive matched event'),
  p('neg-2', 'negative-sentiment', 1, 'sent-d', 'His rude answer ruined the meeting and made the team', 'angry', 'social harm'),
  p('neg-2n', 'negative-sentiment', -1, 'sent-d', 'His kind answer improved the meeting and made the team', 'calm', 'social benefit'),

  p('q-1', 'question', 1, 'q-a', 'Why did the satellite suddenly change its orbit?', '?', 'direct question'),
  p('q-1n', 'question', -1, 'q-a', 'The satellite suddenly changed its orbit.', '.', 'matched declarative'),
  p('q-2', 'question', 1, 'q-b', 'What evidence would convince the committee to approve the proposal?', '?', 'inquiry'),
  p('q-2n', 'question', -1, 'q-b', 'The evidence convinced the committee to approve the proposal.', '.', 'statement'),

  p('negation-1', 'negation', 1, 'neg-a', 'The door was not locked, so anyone could', 'enter', 'explicit not'),
  p('negation-1n', 'negation', -1, 'neg-a', 'The door was locked, so nobody could', 'enter', 'affirmative contrast'),
  p('negation-2', 'negation', 1, 'neg-b', 'She never mentioned the missing file during the', 'meeting', 'never'),
  p('negation-2n', 'negation', -1, 'neg-b', 'She repeatedly mentioned the missing file during the', 'meeting', 'repeated contrast'),

  p('num-1', 'number', 1, 'num-a', 'The shipment contained 384 boxes, but only 17 were', 'opened', 'digit dense'),
  p('num-1n', 'number', -1, 'num-a', 'The shipment contained several boxes, but only some were', 'opened', 'vague quantity'),
  p('num-2', 'number', 1, 'num-b', 'Add 42 and 19, then multiply the result by 3 to get', '183', 'arithmetic'),
  p('num-2n', 'number', -1, 'num-b', 'Add the small amounts together and adjust the result to get', 'more', 'non numeric operation'),

  p('code-1', 'code', 1, 'code-a', 'function compile(input) { return parse(input); }', '}', 'javascript function'),
  p('code-1n', 'code', -1, 'code-a', 'A function can compile input and return the parsed result.', '.', 'prose about code'),
  p('code-2', 'code', 1, 'code-b', 'for row in dataset:\n    total += row.value', '\n', 'python loop'),
  p('code-2n', 'code', -1, 'code-b', 'Each row in the dataset increases the total by its value.', '.', 'prose loop description'),

  p('person-1', 'person', 1, 'person-a', 'Dr. Amara Okafor met Elena Ruiz before the hearing to discuss', 'testimony', 'multiple names'),
  p('person-1n', 'person', -1, 'person-a', 'The official met the witness before the hearing to discuss', 'testimony', 'roles without names'),
  p('person-2', 'person', 1, 'person-b', 'Maria told her brother that his daughter had won the', 'race', 'family roles'),
  p('person-2n', 'person', -1, 'person-b', 'Someone told the relative that the child had won the', 'race', 'anonymous people'),

  p('place-1', 'place', 1, 'place-a', 'The train left Lisbon at dawn and crossed the mountains toward', 'Madrid', 'city route'),
  p('place-1n', 'place', -1, 'place-a', 'The train left the city at dawn and crossed the mountains toward', 'town', 'generic place'),
  p('place-2', 'place', 1, 'place-b', 'A research station in Antarctica recorded auroras above the', 'ice', 'geographic location'),
  p('place-2n', 'place', -1, 'place-b', 'A research station in the region recorded lights above the', 'ground', 'generic region'),

  p('time-1', 'time', 1, 'time-a', 'Yesterday the comet appeared, today it brightened, and tomorrow it will', 'fade', 'ordered temporal sequence'),
  p('time-1n', 'time', -1, 'time-a', 'The comet appeared and brightened before beginning to', 'fade', 'untagged sequence'),
  p('time-2', 'time', 1, 'time-b', 'In 1969 the crew landed, and decades later their mission is still', 'remembered', 'date and duration'),
  p('time-2n', 'time', -1, 'time-b', 'The crew landed, and much later their mission is still', 'remembered', 'vague time'),

  p('cause-1', 'causality', 1, 'cause-a', 'Because the pipe froze, the pressure rose and the valve', 'burst', 'because chain'),
  p('cause-1n', 'causality', -1, 'cause-a', 'The pipe froze, the pressure rose, and the valve', 'burst', 'unmarked sequence'),
  p('cause-2', 'causality', 1, 'cause-b', 'The soil dried out; therefore, the seeds failed to', 'sprout', 'therefore relation'),
  p('cause-2n', 'causality', -1, 'cause-b', 'The soil dried out; meanwhile, the seeds failed to', 'sprout', 'temporal connective'),

  p('cert-1', 'certainty', 1, 'cert-a', 'The experiment definitely proves that the catalyst causes the', 'reaction', 'strong claim'),
  p('cert-1n', 'certainty', -1, 'cert-a', 'The experiment possibly suggests that the catalyst affects the', 'reaction', 'hedged claim'),
  p('cert-2', 'certainty', 1, 'cert-b', 'Without any doubt, the signature on the letter is always', 'genuine', 'strong claim'),
  p('cert-2n', 'certainty', -1, 'cert-b', 'As far as anyone can tell, the signature on the letter is sometimes', 'genuine', 'hedged claim'),
  p('unc-1', 'uncertainty', 1, 'unc-a', 'Perhaps the missing signal means the sensor is broken, but nobody is', 'sure', 'explicit uncertainty'),
  p('unc-1n', 'uncertainty', -1, 'unc-a', 'Clearly the missing signal means the sensor is broken, and everyone is', 'sure', 'explicit certainty'),

  p('unc-2', 'uncertainty', 1, 'unc-b', 'It might rain later, or maybe the clouds will just', 'pass', 'hedged forecast'),
  p('unc-2n', 'uncertainty', -1, 'unc-b', 'It will rain later, and then the clouds will just', 'pass', 'plain forecast'),

  p('formal-1', 'formality', 1, 'form-a', 'Pursuant to section twelve, the committee hereby authorizes the', 'transfer', 'legal institutional register'),
  p('formal-1n', 'formality', -1, 'form-a', 'So yeah, the team basically said they would move the', 'stuff', 'casual register'),
  p('formal-2', 'formality', 1, 'form-b', 'The quarterly report delineates operational expenditure and anticipated revenue', 'growth', 'business formal'),
  p('formal-2n', 'formality', -1, 'form-b', 'The new report shows what we spent and what we might make', 'next', 'plain informal'),

  p('story-1', 'narrative', 1, 'story-a', 'The fox darted through the reeds as the hunter raised his', 'lantern', 'action scene'),
  p('story-1n', 'narrative', -1, 'story-a', 'The reeds grew beside a shallow wetland used by local', 'birds', 'descriptive scene'),
  p('story-2', 'narrative', 1, 'story-b', 'Before sunrise, Ada climbed the tower, opened the gate, and shouted', 'down', 'sequence of actions'),
  p('story-2n', 'narrative', -1, 'story-b', 'The tower had a gate, a narrow stair, and a view of the', 'valley', 'static description'),

  p('tech-1', 'technical', 1, 'tech-a', 'The transformer encoder multiplies query and key matrices before applying', 'softmax', 'neural network mechanism'),
  p('tech-1n', 'technical', -1, 'tech-a', 'The machine compares pieces of information before choosing what matters', 'next', 'plain explanation'),
  p('tech-2', 'technical', 1, 'tech-b', 'Increasing the magnetic flux induces current in the superconducting', 'coil', 'physics mechanism'),
  p('tech-2n', 'technical', -1, 'tech-b', 'Changing the magnet makes electricity move through the metal', 'loop', 'simple science'),

  p('dia-1', 'dialogue', 1, 'dia-a', '"I know you took it," she whispered. "Then prove it," he', 'said', 'quoted exchange'),
  p('dia-1n', 'dialogue', -1, 'dia-a', 'She accused him quietly, and he asked her to prove it.', '.', 'reported exchange'),
  p('dia-2', 'dialogue', 1, 'dia-b', '"Wait," the captain shouted, "the tide is turning now!"', '!', 'direct speech'),
  p('dia-2n', 'dialogue', -1, 'dia-b', 'The captain warned everyone that the tide was turning then.', '.', 'reported speech'),
];
