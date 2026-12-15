// Plusieurs threads de calcul : les bots d'un tour réfléchissent en parallèle, et l'analyse du
// Stratège pour le joueur répartit ses tirages entre tous les threads.

export class Pool {
  constructor(size) {
    this.workers = Array.from({ length: size }, () => ({ w: new Worker(new URL("./compute.js", import.meta.url), { type: "module" }), busy: 0 }));
    this.next = 1;
    this.waiting = new Map();
    for (const slot of this.workers) {
      slot.w.onmessage = ({ data }) => {
        const job = this.waiting.get(data.id);
        if (!job) return;
        this.waiting.delete(data.id);
        job.slot.busy -= 1;
        if (data.error) job.reject(new Error(data.error));
        else job.resolve(data.result);
      };
    }
  }

  get size() {
    return this.workers.length;
  }

  /** Une tâche sur le thread le moins occupé (ou sur le thread `index`). */
  call(spec, method, view, args, index = null) {
    const slot = index !== null ? this.workers[index % this.workers.length] : this.workers.reduce((a, b) => (b.busy < a.busy ? b : a));
    const id = this.next++;
    slot.busy += 1;
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject, slot });
      slot.w.postMessage({ id, spec, method, view, args });
    });
  }
}
