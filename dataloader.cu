#include "dataloader.h"
#include <memory>

#ifdef _WIN32
Text FolderPaths(const str& folder, const int filenums) 
{
    Text files;

    str search_path = folder + "\\*";
    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(search_path.c_str(), &fd);

    if (hFind == INVALID_HANDLE_VALUE) {
        std::cerr << "Cannot open directory: " << folder << "\n";
        return files;
    }

    auto closer = [](HANDLE h){ if (h != INVALID_HANDLE_VALUE) FindClose(h); };
    std::unique_ptr<void, decltype(closer)> guard(hFind, closer);

    do {
        if (fd.cFileName[0] == '.') continue;
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
            files.emplace_back(fd.cFileName);
        }
    } while (FindNextFileA(hFind, &fd));

    std::sort(files.begin(), files.end());
    if (filenums <= 0) return files;

    if (static_cast<int>(files.size()) < filenums)
    {
        std::cerr << "Not enough files in directory... num files: " << files.size() << "\n";
    }

    const size_t limit = std::min(static_cast<size_t>(filenums), files.size());
    files.resize(limit);
    return files;
}

#else
Text FolderPaths(const str& folder, const int filenums)
{
    Text files;
 
    DIR* raw_dir = opendir(folder.c_str());
    if (!raw_dir) {
        std::cerr << "Cannot open directory: " << folder << "\n";
        return files;
    }
    std::unique_ptr<DIR, decltype(&closedir)> dir(raw_dir, &closedir);
 
    struct dirent* entry;
    while ((entry = readdir(dir.get())) != nullptr) {
        if (entry->d_name[0] == '.') continue;
 
        str fullPath = folder + "/" + entry->d_name;
 
        struct stat st{};
        if (stat(fullPath.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            files.emplace_back(entry->d_name);
        }
    }
    std::sort(files.begin(), files.end());
    if (filenums <= 0) return files;
 
    if (static_cast<int>(files.size()) < filenums) {
        std::cerr << "Not enough files in directory... num files: "
                  << files.size() << "\n";
    }
 
    const size_t limit = std::min(static_cast<size_t>(filenums), files.size());
    files.resize(limit);
    return files;
}
#endif
