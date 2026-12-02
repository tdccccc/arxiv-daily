/**
 * Fill {{name}} placeholders in a prompt template. Single braces (e.g. JSON
 * examples) are left alone. Throws if any {{...}} placeholder remains unfilled,
 * which catches template typos and missing variables at call time.
 */
export function renderPrompt(
  template: string,
  vars: Record<string, string>,
): string {
  return template.replace(/\{\{(\w+)\}\}/g, (match, key: string) => {
    if (!Object.prototype.hasOwnProperty.call(vars, key) || vars[key] === undefined) {
      throw new Error(`renderPrompt: unfilled placeholder ${match}`);
    }
    return vars[key];
  });
}
