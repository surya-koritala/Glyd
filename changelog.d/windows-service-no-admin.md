- `glyd service install` on Windows no longer needs an administrator: the scheduled task is made for your account's logon alone (from
  Task Scheduler's XML), which a standard account may make, where `schtasks /SC ONLOGON` made a task for every user's logon and was
  refused outside an elevated window. The task also has no time limit (Task Scheduler's default ended it after 72 hours), starts
  and stays on a laptop's battery, and runs at normal priority. Where Task Scheduler still refuses it (a policy), the service
  starts at logon from your Run key instead; `glyd service uninstall` removes either.
