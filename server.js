const net = require("net");

let board = null;

const server = net.createServer((socket) => {

    console.log("Device connected:", socket.remoteAddress);

    let buffer = "";

    socket.on("data", (data) => {
        buffer += data.toString();

        // Process message(s) if newline is found
        let nIndex;
        while ((nIndex = buffer.indexOf('\n')) !== -1) {
            const msg = buffer.substring(0, nIndex).trim();
            buffer = buffer.substring(nIndex + 1);

            if (!msg) continue;
            console.log("Received:", msg);

            if (msg === "BOARD") {
                board = socket;
                console.log("IoT Board registered");
            } else if (msg === "DROWSY") {
                if (board) board.write("BUZZ\n");
            } else if (msg === "DISTRACTED") {
                if (board) board.write("ALERT\n");
            }
        }
    });

    socket.on("error", (err) => {
        console.error("Socket error:", err.message);
    });

    socket.on("close", () => {
        if (socket === board) {
            board = null;
            console.log("IoT board disconnected");
        }
    });
});

server.listen(5000, () => {
    console.log("Server listening on port 5000");
});