# WSL crash loop after an out-of-memory kill

Seen 2026-11-02. One out-of-memory kill takes down the whole distro. Every WSL process sits in `init.scope`, whose
`OOMPolicy=stop` makes systemd stop the scope 90 seconds later. The instance then restarts on the same kernel,
reports the same kill and stops again, every 2.4 minutes with no new kill, until the VM stops.

**Fix in place:** `DefaultOOMPolicy=continue` in `/etc/systemd/system.conf.d/oom.conf` sets the scope to `continue`,
which should limit a kill to its process. No real kill has tested this yet.
