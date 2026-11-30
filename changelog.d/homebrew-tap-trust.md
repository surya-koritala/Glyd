- Homebrew 6 loads a formula from a third-party tap only once it is trusted: the install lines say `brew trust --formula surya-koritala/glyd/glyd`
  before `brew install surya-koritala/glyd/glyd`, and the release's install check trusts it as a user does. Without it, Homebrew 6 refuses the formula
  ("Refusing to load formula surya-koritala/glyd/glyd from untrusted tap").
