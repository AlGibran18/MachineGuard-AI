// Command caddy is the standard Caddy server, built with the patched dependencies in go.mod.
package main

import (
	"fmt"
	"net"
	"os"
	"time"

	caddycmd "github.com/caddyserver/caddy/v2/cmd"
	_ "github.com/caddyserver/caddy/v2/modules/standard"
)

func main() {
	// The image has no shell or tools, so the container health check runs this binary.
	if len(os.Args) == 2 && os.Args[1] == "healthcheck" {
		connection, err := net.DialTimeout("tcp", "127.0.0.1:443", 3*time.Second)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		connection.Close()
		return
	}
	caddycmd.Main()
}
