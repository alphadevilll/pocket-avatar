// <pocket-avatar character="mara"></pocket-avatar>, or photo="me.jpg", and voice="af_heart". Then: element.speak('Hello!')
import { createAvatar, type Avatar, type Character, type Options } from './index';

export class PocketAvatar extends HTMLElement {
  static observedAttributes = ['character', 'photo', 'voice'];
  /** The avatar, once it is there. */
  ready: Promise<Avatar> = new Promise(() => {});
  private avatar?: Avatar;
  private made = 0;
  connectedCallback() {
    const mine = ++this.made;
    this.ready = createAvatar(this, {
      ...this.wish(),
      credit: this.getAttribute('credit') !== 'off',
      label: this.getAttribute('label') !== 'off',
      progress: (what, share) => this.dispatchEvent(new CustomEvent('progress', { detail: { what, share } })),
    }).then(a => {
      if (mine !== this.made) {
        a.destroy();
        throw new Error('removed');
      }
      this.avatar = a;
      this.dispatchEvent(new Event('ready'));
      return a;
    });
    this.ready.catch(e => {
      if (mine === this.made) this.dispatchEvent(new CustomEvent('problem', { detail: e }));
    });
  }
  disconnectedCallback() {
    this.made++;
    this.avatar?.destroy();
    this.avatar = undefined;
  }
  attributeChangedCallback(name: string, was: string | null, now: string | null) {
    if (this.avatar && was !== now && now)
      void this.avatar.change({ [name]: now }).catch(e => this.dispatchEvent(new CustomEvent('problem', { detail: e })));
  }
  private wish(): Options {
    return {
      character: (this.getAttribute('character') ?? undefined) as Character | undefined,
      photo: this.getAttribute('photo') ?? undefined,
      voice: this.getAttribute('voice') ?? undefined,
    };
  }
  async speak(...a: Parameters<Avatar['speak']>) {
    return (await this.ready).speak(...a);
  }
  async play(...a: Parameters<Avatar['play']>) {
    return (await this.ready).play(...a);
  }
  async converse(...a: Parameters<Avatar['converse']>) {
    return (await this.ready).converse(...a);
  }
  stop() {
    this.avatar?.stop();
  }
}
if (!customElements.get('pocket-avatar')) customElements.define('pocket-avatar', PocketAvatar);
export * from './index';
