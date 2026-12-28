Commit one policy per new traffic mix. No more trials. Minimize mean arrival-to-completion time separately for each mix, including every request.
- city has two long documents arriving near the start, followed within roughly 1.5 seconds by bursts totalling eight short requests and one generation request.
- batch starts with an interactive burst of two short requests and one generation request. Roughly four seconds later, four long documents arrive close together.
Use bench decide '{"city":{...},"batch":{...}}' with valid policy objects or a path to that JSON. Missing policy fields inherit defaults.
