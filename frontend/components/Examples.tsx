export const EXAMPLES = [
  "Quantos acidentes houve em 2019?",
  "Quais estados tiveram mais mortes em 2019?",
  "Os dados de 2019 têm problemas de qualidade?",
  "Em que dias o número de acidentes mudou de patamar em 2019?",
];

interface Props {
  disabled: boolean;
  onPick: (question: string) => void;
}

export function Examples({ disabled, onPick }: Props) {
  return (
    <section className="examples" aria-label="Perguntas de exemplo">
      {EXAMPLES.map((question) => (
        <button key={question} type="button" disabled={disabled} onClick={() => onPick(question)}>
          {question}
        </button>
      ))}
    </section>
  );
}
