import { Tokenizer } from '@huggingface/tokenizers';

type Json = Record<string, unknown>;

export interface TextCodec {
  /** `lead` counts special tokens the model expects in front, which are not part of the text. */
  encode(text: string, limit: number): { ids: number[]; lead: number };
  /** One token as readable text, keeping its leading space. */
  text(id: number): string;
}

/** Older GPT-2-style repos publish the vocabulary and merge list instead of tokenizer.json. */
function fromVocabulary(vocab: Record<string, number>, merges: string, config: Json): Json {
  const content = (value: unknown) => (typeof value === 'string' ? value : (value as { content?: string } | undefined)?.content);
  const special = [...new Set([content(config.bos_token), content(config.eos_token), content(config.unk_token), content(config.pad_token), '<|endoftext|>'])]
    .filter((token): token is string => !!token && token in vocab);
  const bos = content(config.bos_token);
  const leads = config.add_bos_token === true && !!bos && bos in vocab;
  return {
    version: '1.0',
    added_tokens: special.map((token) => ({ id: vocab[token], content: token, single_word: false, lstrip: false, rstrip: false, normalized: false, special: true })),
    normalizer: null,
    pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: true },
    post_processor: leads ? {
      type: 'TemplateProcessing',
      single: [{ SpecialToken: { id: bos, type_id: 0 } }, { Sequence: { id: 'A', type_id: 0 } }],
      pair: [],
      special_tokens: { [bos]: { id: bos, ids: [vocab[bos]], tokens: [bos] } },
    } : null,
    decoder: { type: 'ByteLevel', add_prefix_space: true, trim_offsets: true, use_regex: true },
    model: { type: 'BPE', dropout: null, unk_token: null, continuing_subword_prefix: '', end_of_word_suffix: '', fuse_unk: false, vocab, merges: merges.split('\n').filter((line) => line && !line.startsWith('#version')) },
  };
}

export async function openTokenizer(read: (name: string) => Promise<string | undefined>): Promise<TextCodec> {
  const [json, configText] = await Promise.all([read('tokenizer.json'), read('tokenizer_config.json')]);
  const config = configText ? JSON.parse(configText) as Json : {};
  let definition: Json;
  if (json) {
    definition = JSON.parse(json) as Json;
  } else {
    const [vocab, merges] = await Promise.all([read('vocab.json'), read('merges.txt')]);
    if (!vocab || !merges) throw new Error('This model has no tokenizer that can be read here. It needs tokenizer.json, or vocab.json with merges.txt.');
    definition = fromVocabulary(JSON.parse(vocab) as Record<string, number>, merges, config);
  }
  const tokenizer = new Tokenizer(definition, config);
  return {
    encode(text, limit) {
      const plain = tokenizer.encode(text, { add_special_tokens: false }).ids;
      const full = tokenizer.encode(text, { add_special_tokens: true }).ids;
      const lead = full.findIndex((_, i) => plain.length > 0 && plain.every((id, j) => full[i + j] === id));
      const front = lead > 0 ? full.slice(0, lead) : [];
      return { ids: [...front, ...plain].slice(0, limit), lead: front.length };
    },
    text(id) {
      const word = tokenizer.decode([id], { skip_special_tokens: false, clean_up_tokenization_spaces: false });
      return tokenizer.id_to_token(id)?.startsWith('▁') && !word.startsWith(' ') ? ` ${word}` : word;
    },
  };
}
