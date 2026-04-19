#include <iostream>
#include <cstring>
#include <cstdlib>

#include <unistd.h>
#include <arpa/inet.h>

#define PORT 8080
#define CHUNK_SIZE (1024 * 1024)

int send_all(int sock, char* data, int size)
{
    int total_sent = 0;

    while (total_sent < size)
    {
        int bytes = send(sock,
                         data + total_sent,
                         size - total_sent,
                         0);

        if (bytes <= 0)
        {
            return -1;
        }

        total_sent += bytes;
    }

    return total_sent;
}

int main()
{
    int server_fd;
    int client_sock;

    sockaddr_in address;

    server_fd = socket(AF_INET, SOCK_STREAM, 0);

    if (server_fd < 0)
    {
        std::cerr << "Socket creation failed\n";
        return -1;
    }

    address.sin_family = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port = htons(PORT);

    if (bind(server_fd, (sockaddr*)&address, sizeof(address)) < 0)
    {
        std::cerr << "Bind failed\n";
        return -1;
    }

    if (listen(server_fd, 1) < 0)
    {
        std::cerr << "Listen failed\n";
        return -1;
    }

    std::cout << "Server listening on port " << PORT << std::endl;

    client_sock = accept(server_fd, NULL, NULL);

    if (client_sock < 0)
    {
        std::cerr << "Accept failed\n";
        return -1;
    }

    std::cout << "Client connected\n";

    char* buffer = new char[CHUNK_SIZE];

    memset(buffer, 1, CHUNK_SIZE);

    while (true)
    {
        int sent = send_all(client_sock, buffer, CHUNK_SIZE);

        if (sent < 0)
        {
            std::cout << "Client disconnected\n";
            break;
        }

        std::cout << "Sent 1 MB chunk\n";
    }

    delete[] buffer;

    close(client_sock);
    close(server_fd);

    return 0;
}
