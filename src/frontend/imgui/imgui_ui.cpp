#include "frontend/imgui_ui.hpp"
#include <imgui.h>
#include <GLFW/glfw3.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#include <shlobj.h>
#else
#include <dirent.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
double elapsedMs(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
void pathCopy(char* dst, size_t capacity, const std::string& src) {
    std::strncpy(dst, src.c_str(), capacity - 1);
    dst[capacity - 1] = 0;
}

std::string trimString(const std::string& s) {
    size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    size_t last = s.find_last_not_of(" \t\r\n");
    std::string clean = s.substr(first, last - first + 1);
    if (clean.rfind("file://", 0) == 0) clean = clean.substr(7);
    if (clean.size() >= 2 &&
        ((clean.front() == '"' && clean.back() == '"') ||
         (clean.front() == '\'' && clean.back() == '\''))) {
        clean = clean.substr(1, clean.size() - 2);
    }
    first = clean.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    return clean.substr(first, clean.find_last_not_of(" \t\r\n") - first + 1);
}

std::string fileBaseName(const std::string& path) {
    std::string clean = trimString(path);
    size_t slash = clean.find_last_of("/\\");
    std::string fname = (slash == std::string::npos) ? clean : clean.substr(slash + 1);
    size_t dot = fname.find_last_of('.');
    return (dot == std::string::npos) ? fname : fname.substr(0, dot);
}

std::string fileNameOnly(const std::string& path) {
    std::string clean = trimString(path);
    size_t slash = clean.find_last_of("/\\");
    return (slash == std::string::npos) ? clean : clean.substr(slash + 1);
}

std::string fileDirPath(const std::string& path) {
    std::string clean = trimString(path);
    size_t slash = clean.find_last_of("/\\");
    return (slash == std::string::npos) ? "." : clean.substr(0, slash);
}

bool fileExists(const std::string& path) {
    if (path.empty()) return false;
    struct stat st{};
    return stat(path.c_str(), &st) == 0;
}

bool integerInput(const char* label, int& value, int low, int high) {
    if (!ImGui::InputInt(label, &value, 1, 5)) return false;
    value = std::max(low, std::min(high, value));
    return true;
}

bool integerFloatInput(const char* label, float& value, int low, int high) {
    int n = int(std::round(value));
    if (!integerInput(label, n, low, high)) return false;
    value = float(n);
    return true;
}

bool decimalInput1(const char* label, float& value, float low, float high, float step = 1.0f) {
    if (!ImGui::InputFloat(label, &value, step, step * 5.f, "%.1f")) return false;
    if (!std::isfinite(value)) value = low;
    value = std::max(low, std::min(high, value));
    return true;
}

bool decimalInput3(const char* label, float& value, float low, float high, float step = 0.01f) {
    if (!ImGui::InputFloat(label, &value, step, step * 2.f, "%.3f")) return false;
    if (!std::isfinite(value)) value = low;
    value = std::max(low, std::min(high, value));
    return true;
}

static bool openFileDialog(char* out_path, size_t max_len, bool for_model = false) {
#ifdef _WIN32
    OPENFILENAMEA ofn{};
    char selected[2048]{};
    ofn.lStructSize = sizeof ofn;
    ofn.lpstrFile = selected;
    ofn.nMaxFile = sizeof selected;
    ofn.lpstrFilter = for_model
        ? "Template Models (*.json;*.bin;*.shm)\0*.json;*.bin;*.shm\0All files\0*.*\0"
        : "Images (*.bmp;*.png;*.jpg;*.jpeg;*.tif;*.tiff)\0*.bmp;*.png;*.jpg;*.jpeg;*.tif;*.tiff\0All files\0*.*\0";
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameA(&ofn)) {
        pathCopy(out_path, max_len, selected);
        return true;
    }
    return false;
#else
    std::string cmd = for_model
        ? "zenity --file-selection --title=\"Select Model\" --file-filter=\"Models | *.json *.bin *.shm\" --file-filter=\"All files | *\" 2>/dev/null"
        : "zenity --file-selection --title=\"Select Image\" --file-filter=\"Images | *.bmp *.png *.jpg *.jpeg *.tif *.tiff\" --file-filter=\"All files | *\" 2>/dev/null";
    FILE* fp = popen(cmd.c_str(), "r");
    if (!fp) {
        std::string kcmd = for_model
            ? "kdialog --getopenfilename . \"*.json *.bin *.shm\" 2>/dev/null"
            : "kdialog --getopenfilename . \"*.bmp *.png *.jpg *.jpeg *.tif *.tiff\" 2>/dev/null";
        fp = popen(kcmd.c_str(), "r");
    }
    if (fp) {
        char buf[2048]{};
        if (fgets(buf, sizeof buf, fp)) {
            std::string clean = trimString(buf);
            pclose(fp);
            if (!clean.empty()) {
                pathCopy(out_path, max_len, clean);
                return true;
            }
            return false;
        }
        pclose(fp);
    }
    return false;
#endif
}

static std::vector<std::string> openMultiFileDialog(bool for_model = false) {
    std::vector<std::string> files;
#ifdef _WIN32
    OPENFILENAMEA ofn{};
    std::vector<char> buffer(65536, 0);
    ofn.lStructSize = sizeof ofn;
    ofn.lpstrFile = buffer.data();
    ofn.nMaxFile = DWORD(buffer.size());
    ofn.lpstrFilter = for_model
        ? "Template Models (*.json;*.bin;*.shm)\0*.json;*.bin;*.shm\0All files\0*.*\0"
        : "Images (*.bmp;*.png;*.jpg;*.jpeg;*.tif;*.tiff)\0*.bmp;*.png;*.jpg;*.jpeg;*.tif;*.tiff\0All files\0*.*\0";
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR | OFN_ALLOWMULTISELECT | OFN_EXPLORER;
    if (GetOpenFileNameA(&ofn)) {
        const char* p = buffer.data();
        std::string dir = p;
        p += dir.size() + 1;
        if (*p == 0) {
            files.push_back(dir);
        } else {
            while (*p) {
                std::string name = p;
                files.push_back(dir + "\\" + name);
                p += name.size() + 1;
            }
        }
    }
#else
    std::string cmd = for_model
        ? "zenity --file-selection --multiple --separator=\"\n\" --title=\"Select Models\" --file-filter=\"Models | *.json *.bin *.shm\" --file-filter=\"All files | *\" 2>/dev/null"
        : "zenity --file-selection --multiple --separator=\"\n\" --title=\"Select Images\" --file-filter=\"Images | *.bmp *.png *.jpg *.jpeg *.tif *.tiff\" --file-filter=\"All files | *\" 2>/dev/null";
    FILE* fp = popen(cmd.c_str(), "r");
    if (!fp) {
        std::string kcmd = for_model
            ? "kdialog --multiple --separate-output --getopenfilename . \"*.json *.bin *.shm\" 2>/dev/null"
            : "kdialog --multiple --separate-output --getopenfilename . \"*.bmp *.png *.jpg *.jpeg *.tif *.tiff\" 2>/dev/null";
        fp = popen(kcmd.c_str(), "r");
    }
    if (fp) {
        char buf[2048]{};
        while (fgets(buf, sizeof buf, fp)) {
            std::string line = trimString(buf);
            if (!line.empty()) files.push_back(line);
        }
        pclose(fp);
    }
#endif
    return files;
}

static bool isImageExtension(const std::string& ext) {
    std::string lower = ext;
    for (auto& c : lower) c = char(std::tolower(static_cast<unsigned char>(c)));
    return lower == ".bmp" || lower == ".png" || lower == ".jpg" || lower == ".jpeg" ||
           lower == ".tif" || lower == ".tiff" || lower == ".webp";
}

static std::vector<std::string> scanImageDirectory(const std::string& dir_path) {
    std::vector<std::string> files;
#ifdef _WIN32
    std::string search_pattern = dir_path + "\\*";
    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(search_pattern.c_str(), &fd);
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                std::string fname = fd.cFileName;
                size_t dot = fname.find_last_of('.');
                if (dot != std::string::npos && isImageExtension(fname.substr(dot))) {
                    files.push_back(dir_path + "\\" + fname);
                }
            }
        } while (FindNextFileA(hFind, &fd));
        FindClose(hFind);
    }
#else
    DIR* dir = opendir(dir_path.c_str());
    if (dir) {
        struct dirent* entry;
        while ((entry = readdir(dir)) != nullptr) {
            if (entry->d_name[0] == '.') continue;
            std::string fname = entry->d_name;
            size_t dot = fname.find_last_of('.');
            if (dot != std::string::npos && isImageExtension(fname.substr(dot))) {
                std::string full = dir_path;
                if (full.empty() || (full.back() != '/' && full.back() != '\\')) full += "/";
                full += fname;
                struct stat st{};
                if (stat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                    files.push_back(full);
                }
            }
        }
        closedir(dir);
    }
#endif
    std::sort(files.begin(), files.end());
    return files;
}

static bool openFolderDialog(char* out_path, size_t max_len) {
#ifdef _WIN32
    BROWSEINFOA bi{};
    bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
    bi.lpszTitle = "Select Folder";
    PIDLIST_ABSOLUTE pidl = SHBrowseForFolderA(&bi);
    if (pidl) {
        char buf[MAX_PATH]{};
        if (SHGetPathFromIDListA(pidl, buf)) {
            pathCopy(out_path, max_len, buf);
            CoTaskMemFree(pidl);
            return true;
        }
        CoTaskMemFree(pidl);
    }
    return false;
#else
    std::string cmd = "zenity --file-selection --directory --title=\"Select Folder\" 2>/dev/null";
    FILE* fp = popen(cmd.c_str(), "r");
    if (!fp) {
        cmd = "kdialog --getexistingdirectory . 2>/dev/null";
        fp = popen(cmd.c_str(), "r");
    }
    if (fp) {
        char buf[2048]{};
        if (fgets(buf, sizeof buf, fp)) {
            std::string clean = trimString(buf);
            pclose(fp);
            if (!clean.empty()) {
                pathCopy(out_path, max_len, clean);
                return true;
            }
            return false;
        }
        pclose(fp);
    }
    return false;
#endif
}

#ifndef _WIN32
static bool hasLinuxNativeDialogTool() {
    return access("/usr/bin/zenity", X_OK) == 0 || access("/usr/bin/kdialog", X_OK) == 0;
}
#endif

static bool saveFileDialog(char* out_path, size_t max_len, const char* default_name, bool for_model = true) {
#ifdef _WIN32
    OPENFILENAMEA ofn{};
    char selected[2048]{};
    if (default_name) pathCopy(selected, sizeof selected, default_name);
    ofn.lStructSize = sizeof ofn;
    ofn.lpstrFile = selected;
    ofn.nMaxFile = sizeof selected;
    ofn.lpstrFilter = for_model
        ? "JSON Model (*.json)\0*.json\0Binary Model (*.bin)\0*.bin\0All files\0*.*\0"
        : "PNG Image (*.png)\0*.png\0BMP Image (*.bmp)\0*.bmp\0All files\0*.*\0";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR;
    if (GetSaveFileNameA(&ofn)) {
        pathCopy(out_path, max_len, selected);
        return true;
    }
    return false;
#else
    if (!hasLinuxNativeDialogTool()) return false;
    std::string def = default_name ? default_name : (for_model ? "model.json" : "result.png");
    std::string cmd = (access("/usr/bin/zenity", X_OK) == 0)
        ? (std::string("zenity --file-selection --save --confirm-overwrite --filename=\"") + def + "\" 2>/dev/null")
        : (std::string("kdialog --getsavefilename \"") + def + "\" 2>/dev/null");
    FILE* fp = popen(cmd.c_str(), "r");
    if (fp) {
        char buf[2048]{};
        if (fgets(buf, sizeof buf, fp)) {
            std::string clean = trimString(buf);
            pclose(fp);
            if (!clean.empty()) {
                pathCopy(out_path, max_len, clean);
                return true;
            }
            return false;
        }
        pclose(fp);
    }
    return false;
#endif
}

cv::Scalar labelColorBGR(int label) {
    switch (label) {
        case 0: return cv::Scalar(0, 255, 0);
        case 1: return cv::Scalar(0, 170, 255);
        case 2: return cv::Scalar(255, 220, 0);
        case 3: return cv::Scalar(255, 0, 255);
        default: {
            cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(((label * 65 + 120) % 360) / 2, 240, 255));
            cv::Mat bgr;
            cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
            auto v = bgr.at<cv::Vec3b>(0, 0);
            return cv::Scalar(v[0], v[1], v[2]);
        }
    }
}

ImU32 labelColorImU32(int label) {
    cv::Scalar bgr = labelColorBGR(label);
    return IM_COL32(int(bgr[2]), int(bgr[1]), int(bgr[0]), 255);
}

std::vector<std::string> splitPaths(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ';')) {
        std::stringstream ss2(item);
        std::string sub;
        while (std::getline(ss2, sub, ',')) {
            std::string clean = trimString(sub);
            if (!clean.empty()) out.push_back(clean);
        }
    }
    return out;
}
} // namespace

Client::Client() {
    tm_create_options_default(&creation);
    tm_find_options_default(&finding);
    display = 0;
    display_preset = 0;
    show_bounding_box = true;
    show_min_envelope = true;
    show_overlap_box = true;
    show_features = true;
    show_cross_axes = true;
    show_match_index = true;
    show_match_score = true;
    overlay_judge = true;
    line_width = 1;
    cv::setNumThreads(1);
    status = is_english
        ? "Ready. Please load a template image and a scene image."
        : "就绪。请选择并加载模板图像与待测图像。";
}

Client::~Client() {
    tm_results_free(results);
    results = nullptr;
    for (auto& m : models) {
        if (m.handle) tm_model_free(m.handle);
        m.handle = nullptr;
    }
    if (owns_standalone_model && model) tm_model_free(model);
    model = nullptr;
    if (scene_texture) glDeleteTextures(1, &scene_texture);
    if (template_texture) glDeleteTextures(1, &template_texture);
}

bool Client::check(int code) {
    if (code == TM_OK) return true;
    status = tm_last_error();
    return false;
}

void Client::clearResults() {
    tm_results_free(results);
    results = nullptr;
    details.clear();
    rows.clear();
    row_labels.clear();
    row_pool_indices.clear();
    contours.clear();
    bounding_boxes.clear();
    selected_match_row = -1;
    rendered = scene.clone();
}

void Client::invalidateModel() {
    if (owns_standalone_model && model) {
        tm_model_free(model);
        model = nullptr;
        owns_standalone_model = false;
    }
    if (models.empty()) {
        model = nullptr;
        features.clear();
        preview_image.release();
    }
    show_template_features = false;
    clearResults();
}

std::string Client::findMaskForTemplate(const std::string& tpl_file) const {
    std::string clean = trimString(tpl_file);
    auto dot = clean.find_last_of('.');
    if (dot != std::string::npos) {
        std::string ext = clean.substr(dot);
        for (const std::string& mext : {ext, std::string(".png"), std::string(".bmp")}) {
            std::string sibling = clean.substr(0, dot) + "_mask" + mext;
            if (fileExists(sibling)) return sibling;
        }
    }
    return "";
}

bool Client::load(const char* path, cv::Mat& image) {
    if (!path) {
        status = tr("Invalid image path.", "无效的图像路径。");
        return false;
    }
    std::string clean = trimString(path);
    if (clean.empty()) {
        status = tr("Please select an image path.", "请选择图像路径。");
        return false;
    }

    if (&image == &tpl) pathCopy(template_path, sizeof template_path, clean);
    else if (&image == &scene) pathCopy(scene_path, sizeof scene_path, clean);
    else if (&image == &mask) pathCopy(mask_path, sizeof mask_path, clean);

    cv::Mat decoded = cv::imread(clean, cv::IMREAD_GRAYSCALE);
    if (decoded.empty()) {
        status = std::string(tr("Cannot read image: ", "无法读取图像: ")) + clean;
        return false;
    }
    image = decoded;

    if (&image == &tpl) {
        tpl_raw = cv::imread(clean, cv::IMREAD_UNCHANGED);
        if (tpl_raw.empty()) tpl_raw = tpl.clone();
        pending_new_model = true;
        mask_painting = false;
        roi[0] = 0;
        roi[1] = 0;
        roi[2] = tpl.cols;
        roi[3] = tpl.rows;
        roi_enabled = false;
        template_display = 0;
        preview_level = 0;
        show_template_features = false;
        mask_erase_mode = false;
        mask_restore_mode = false;
        features.clear();
        preview_image.release();
        mask.release();
        mask_path[0] = 0;
        template_view.fit_pending = true;
        status = std::string(tr("Loaded template image: ", "已加载模板图像: ")) + clean;
    } else if (&image == &scene) {
        clearResults();
        scene_view.fit_pending = true;
        status = std::string(tr("Loaded test image: ", "已加载待测图像: ")) + clean;
    } else if (&image == &mask) {
        cv::threshold(image, image, 127, 255, cv::THRESH_BINARY);
        status = std::string(tr("Loaded mask image: ", "已载入蒙版图像: ")) + clean;
    }
    return true;
}

bool Client::loadTemplateImage(const std::string& filepath) {
    pathCopy(template_path, sizeof template_path, filepath);
    return load(template_path, tpl);
}

bool Client::loadSourceImage(const std::string& filepath) {
    scene_folder_files.clear();
    scene_folder_index = 0;
    scene_folder_dir.clear();
    std::string copy = filepath;
    pathCopy(scene_path, sizeof scene_path, copy);
    return load(scene_path, scene);
}

bool Client::loadMaskImage(const std::string& filepath) {
    std::string clean = trimString(filepath);
    if (clean.empty()) return false;
    cv::Mat decoded = cv::imread(clean, cv::IMREAD_GRAYSCALE);
    if (decoded.empty()) {
        status = std::string(tr("Cannot read mask image: ", "无法读取蒙版图像: ")) + clean;
        return false;
    }
    cv::Mat base = tpl;
    if (!base.empty() && decoded.size() != base.size()) {
        cv::resize(decoded, decoded, base.size(), 0, 0, cv::INTER_NEAREST);
    }
    cv::threshold(decoded, mask, 127, 255, cv::THRESH_BINARY);
    pathCopy(mask_path, sizeof mask_path, clean);
    status = std::string(tr("Loaded mask image: ", "已读取蒙版图像: ")) + clean;
    return true;
}

bool Client::saveMaskImage(const std::string& filepath) {
    std::string clean = trimString(filepath);
    if (clean.empty()) return false;
    if (mask.empty()) {
        if (tpl.empty()) {
            status = tr("No template or mask image to save.", "无可保存的蒙版图像。");
            return false;
        }
        mask = cv::Mat(tpl.size(), CV_8UC1, cv::Scalar(255));
    }
    cv::Mat bin_mask;
    cv::threshold(mask, bin_mask, 127, 255, cv::THRESH_BINARY);
    if (!cv::imwrite(clean, bin_mask)) {
        status = std::string(tr("Failed to save mask image: ", "保存蒙版图像失败: ")) + clean;
        return false;
    }
    pathCopy(mask_path, sizeof mask_path, clean);
    status = std::string(tr("Saved mask image: ", "已保存蒙版图像: ")) + clean;
    return true;
}

void Client::clearMask() {
    mask.release();
    mask_path[0] = 0;
    mask_erase_mode = false;
    mask_restore_mode = false;
    mask_painting = false;
    if (active_model_idx >= 0 && active_model_idx < int(models.size())) {
        models[active_model_idx].mask_image.release();
    }
    status = tr("Mask cleared. Click Create Model to restore all features.", "已清除蒙版，点击“创建模板”可恢复全部特征点。");
}

void Client::paintMaskAt(int x, int y, int radius, bool restore) {
    const cv::Mat& canvas_img = (show_template_features && template_display != 0 && !preview_image.empty())
        ? preview_image
        : tpl;
    if (canvas_img.empty()) return;
    if (mask.empty() || mask.size() != canvas_img.size()) {
        mask = cv::Mat(canvas_img.size(), CV_8UC1, cv::Scalar(255));
    }
    cv::circle(mask, cv::Point(x, y), std::max(1, radius), cv::Scalar(restore ? 254 : 0), -1);
}

size_t Client::activeFeatureCount() const {
    if (mask.empty()) return features.size();
    size_t cnt = 0;
    const int scale = (1 << std::max(0, preview_level));
    for (const auto& f : features) {
        int fx = static_cast<int>(std::round(f.x * scale));
        int fy = static_cast<int>(std::round(f.y * scale));
        if (fx < 0 || fx >= mask.cols || fy < 0 || fy >= mask.rows || mask.at<uchar>(fy, fx) > 127) ++cnt;
    }
    return cnt;
}

bool Client::loadSceneFolder(const std::string& dir_path, const std::string& initial_file) {
    std::string clean_dir = trimString(dir_path);
    if (clean_dir.empty()) return false;
    auto files = scanImageDirectory(clean_dir);
    if (files.empty()) {
        status = std::string(tr("No supported images found in folder: ", "文件夹中未找到支持的图像: ")) + clean_dir;
        return false;
    }
    scene_folder_dir = clean_dir;
    scene_folder_files = std::move(files);
    scene_folder_index = 0;

    if (!initial_file.empty()) {
        std::string target_name = fileNameOnly(initial_file);
        for (size_t i = 0; i < scene_folder_files.size(); ++i) {
            if (fileNameOnly(scene_folder_files[i]) == target_name) {
                scene_folder_index = i;
                break;
            }
        }
    }
    selectSceneIndex(scene_folder_index);
    return true;
}

void Client::selectSceneIndex(size_t idx) {
    if (scene_folder_files.empty()) return;
    if (idx >= scene_folder_files.size()) idx = 0;
    scene_folder_index = idx;
    const std::string& cur = scene_folder_files[scene_folder_index];
    pathCopy(scene_path, sizeof scene_path, cur);
    if (load(scene_path, scene)) {
        char buf[512];
        if (is_english) {
            std::snprintf(buf, sizeof buf, "[%zu/%zu] %s (Click Match to view results)",
                          scene_folder_index + 1, scene_folder_files.size(), fileNameOnly(cur).c_str());
        } else {
            std::snprintf(buf, sizeof buf, "[%zu/%zu] %s（点击匹配按钮查看结果）",
                          scene_folder_index + 1, scene_folder_files.size(), fileNameOnly(cur).c_str());
        }
        status = buf;
    }
}

void Client::prevSceneImage() {
    if (scene_folder_files.empty()) return;
    size_t next_idx = (scene_folder_index == 0) ? (scene_folder_files.size() - 1) : (scene_folder_index - 1);
    selectSceneIndex(next_idx);
}

void Client::nextSceneImage() {
    if (scene_folder_files.empty()) return;
    size_t next_idx = (scene_folder_index + 1) % scene_folder_files.size();
    selectSceneIndex(next_idx);
}

bool Client::autoSettings() {
    if (tpl.empty()) {
        status = tr("Load a template image first.", "请先加载模板图像。");
        return false;
    }
    cv::Mat cropped, cropped_mask;
    crop(cropped, cropped_mask);
    if (cropped.empty()) return false;
    tm_image image{cropped.data, cropped.cols, cropped.rows, cropped.step};
    int updated = 0;
    if (!check(tm_auto_create_options(&image, &creation, &updated))) return false;
    status = tr("Updated automatic contrast and angle step.", "已自动估算对比度阈值与角度步长。");
    return true;
}

bool Client::refreshFeatures() {
    features.clear();
    if (!model) return false;
    int count_lv = int(tm_model_level_count(model));
    preview_level = std::max(0, std::min(std::max(0, count_lv - 1), preview_level));
    size_t n = 0;
    int w = 0, h = 0;
    if (!check(tm_model_features(model, preview_level, nullptr, 0, &n, &w, &h))) return false;
    features.resize(n);
    if (n > 0 && !check(tm_model_features(model, preview_level, features.data(), n, &n, &w, &h))) return false;

    if (model_from_template && !model_image.empty()) {
        preview_image = model_image.clone();
        for (int i = 0; i < preview_level; ++i) {
            cv::Mat next;
            cv::pyrDown(preview_image, next, cv::Size(std::max(1, preview_image.cols / 2),
                                                      std::max(1, preview_image.rows / 2)));
            preview_image = next;
        }
        if (preview_image.cols != w || preview_image.rows != h) {
            preview_image = cv::Mat::zeros(std::max(1, h), std::max(1, w), CV_8UC1);
        }
    } else {
        preview_image = cv::Mat::zeros(std::max(1, h), std::max(1, w), CV_8UC1);
    }
    return true;
}

void Client::previewModel(int idx) {
    if (idx < 0 || idx >= int(models.size())) {
        active_model_idx = -1;
        model = nullptr;
        features.clear();
        preview_image.release();
        show_template_features = false;
        return;
    }
    active_model_idx = idx;
    const auto& sm = models[idx];
    model = sm.handle;
    creation = sm.create_params;
    model_image = sm.template_image.clone();
    model_from_template = sm.model_from_template && !model_image.empty();
    if (!sm.mask_image.empty()) mask = sm.mask_image.clone();
    else mask.release();
    preview_level = 0;
    refreshFeatures();
    show_template_features = true;
    template_display = 1;
    template_view.fit_pending = true;
}

bool Client::addModelFromImage(const std::string& filepath) {
    std::string clean = trimString(filepath);
    if (clean.empty() || !fileExists(clean)) return false;
    cv::Mat img = cv::imread(clean, cv::IMREAD_GRAYSCALE);
    if (img.empty()) return false;

    tm_create_options cp = creation;
    cp.template_id = int(models.size()) + 1;
    tm_image ti{img.data, img.cols, img.rows, img.step};

    cv::Mat m_img;
    std::string m_file = findMaskForTemplate(clean);
    if (!m_file.empty()) {
        m_img = cv::imread(m_file, cv::IMREAD_GRAYSCALE);
        if (!m_img.empty() && m_img.size() != img.size()) m_img.release();
    }
    tm_image mi{};
    if (!m_img.empty()) mi = {m_img.data, m_img.cols, m_img.rows, m_img.step};

    tm_model* next = nullptr;
    if (!check(tm_model_create(&ti, m_img.empty() ? nullptr : &mi, &cp, &next))) return false;

    size_t n_feat = 0;
    int mw = img.cols, mh = img.rows;
    tm_model_features(next, 0, nullptr, 0, &n_feat, &mw, &mh);
    tm_model_get_options(next, &cp);

    ModelEntry entry;
    entry.handle = next;
    entry.name = fileBaseName(clean);
    if (entry.name.empty()) entry.name = "Model_" + std::to_string(models.size() + 1);
    entry.source_path = clean;
    entry.template_image = img.clone();
    entry.mask_image = m_img.clone();
    entry.create_params = cp;
    entry.num_features = n_feat;
    entry.width = mw;
    entry.height = mh;
    entry.enabled = true;
    entry.model_from_template = true;

    models.push_back(std::move(entry));
    active_model_idx = int(models.size()) - 1;
    tpl = img.clone();
    pathCopy(template_path, sizeof template_path, clean);
    previewModel(active_model_idx);
    return true;
}

bool Client::addModelFromFile(const std::string& filepath) {
    std::string clean = trimString(filepath);
    if (clean.empty() || !fileExists(clean)) return false;
    tm_model* next = nullptr;
    if (!check(tm_model_read(clean.c_str(), &next))) return false;

    size_t n_feat = 0;
    int mw = 0, mh = 0;
    tm_model_features(next, 0, nullptr, 0, &n_feat, &mw, &mh);

    ModelEntry entry;
    entry.handle = next;
    entry.name = fileBaseName(clean);
    if (entry.name.empty()) entry.name = "Model_" + std::to_string(models.size() + 1);
    entry.source_path = clean;
    tm_model_get_options(next, &entry.create_params);
    entry.num_features = n_feat;
    entry.width = mw;
    entry.height = mh;
    entry.enabled = true;
    entry.model_from_template = false;

    models.push_back(std::move(entry));
    active_model_idx = int(models.size()) - 1;
    pathCopy(model_path, sizeof model_path, clean);
    previewModel(active_model_idx);
    show_template_features = true;
    return true;
}

void Client::removeModelAt(int idx) {
    if (idx < 0 || idx >= int(models.size())) return;
    if (models[idx].handle) {
        tm_model_free(models[idx].handle);
        models[idx].handle = nullptr;
    }
    models.erase(models.begin() + idx);
    if (models.empty()) {
        active_model_idx = -1;
        pending_new_model = true;
        model = nullptr;
        features.clear();
        preview_image.release();
        show_template_features = false;
    } else {
        if (active_model_idx >= int(models.size())) {
            active_model_idx = int(models.size()) - 1;
        }
        previewModel(active_model_idx);
    }
}

void Client::clearAllModels() {
    for (auto& m : models) {
        if (m.handle) tm_model_free(m.handle);
        m.handle = nullptr;
    }
    models.clear();
    if (owns_standalone_model && model) {
        tm_model_free(model);
        owns_standalone_model = false;
    }
    model = nullptr;
    active_model_idx = -1;
    pending_new_model = true;
    features.clear();
    preview_image.release();
    show_template_features = false;
    clearResults();
    status = tr("All templates cleared.", "已清除所有模板。");
}

void Client::crop(cv::Mat& image, cv::Mat& cropped_mask) {
    image = tpl;
    cropped_mask.release();
    if (tpl.empty()) return;
    if (!roi_enabled) {
        if (!mask.empty()) {
            if (mask.size() == tpl.size()) cropped_mask = mask.clone();
            else cv::resize(mask, cropped_mask, tpl.size(), 0, 0, cv::INTER_NEAREST);
        }
        return;
    }
    cv::Rect r(roi[0], roi[1], roi[2], roi[3]);
    if (roi_type == 0 || std::abs(roi_angle) < 1e-3f) {
        r &= cv::Rect(0, 0, tpl.cols, tpl.rows);
        if (r.width > 0 && r.height > 0) {
            image = tpl(r).clone();
            if (!mask.empty()) {
                if (mask.size() == image.size()) cropped_mask = mask.clone();
                else if (mask.size() == tpl.size()) cropped_mask = mask(r).clone();
                else cv::resize(mask, cropped_mask, image.size(), 0, 0, cv::INTER_NEAREST);
            }
        }
    } else {
        int out_w = std::max(5, r.width);
        int out_h = std::max(5, r.height);
        cv::Point2f c(r.x + r.width * 0.5f, r.y + r.height * 0.5f);
        auto a = cv::getRotationMatrix2D(c, roi_angle, 1.0);
        a.at<double>(0, 2) += out_w * 0.5 - c.x;
        a.at<double>(1, 2) += out_h * 0.5 - c.y;
        cv::warpAffine(tpl, image, a, cv::Size(out_w, out_h), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
        if (!mask.empty()) {
            if (mask.size() == image.size()) cropped_mask = mask.clone();
            else if (mask.size() == tpl.size()) {
                cv::warpAffine(mask, cropped_mask, a, cv::Size(out_w, out_h),
                               cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
            } else {
                cv::resize(mask, cropped_mask, image.size(), 0, 0, cv::INTER_NEAREST);
            }
        }
    }
}

bool Client::create(bool force_append) {
    if (tpl.empty()) {
        status = tr("Please load a template image first.", "请先加载模板图像。");
        return false;
    }
    if (roi_enabled && (roi[2] < 5 || roi[3] < 5)) {
        status = tr("ROI width and height must be at least 5 pixels.", "ROI 宽高至少为 5 像素。");
        return false;
    }

    cv::Mat creation_image, cropped_mask, bin_mask;
    crop(creation_image, cropped_mask);
    if (creation_image.empty()) {
        status = tr("Failed to extract template region.", "提取模板区域失败。");
        return false;
    }
    if (!cropped_mask.empty()) {
        cv::threshold(cropped_mask, bin_mask, 127, 255, cv::THRESH_BINARY);
        if (cv::countNonZero(bin_mask) == 0) {
            status = tr("All template pixels were erased by mask.", "蒙版已擦除全部像素，无法提取特征点。");
            return false;
        }
        if (cv::countNonZero(bin_mask) == bin_mask.cols * bin_mask.rows) {
            bin_mask.release();
        }
    }

    tm_image image{creation_image.data, creation_image.cols, creation_image.rows, creation_image.step};
    tm_image mi{};
    if (!bin_mask.empty()) {
        mi = {bin_mask.data, bin_mask.cols, bin_mask.rows, bin_mask.step};
    }

    const bool update_existing = (!force_append && !pending_new_model &&
                                  active_model_idx >= 0 && active_model_idx < int(models.size()));
    if (creation.template_id <= 0) {
        creation.template_id = update_existing ? models[active_model_idx].create_params.template_id
                                               : (int(models.size()) + 1);
    }
    if (creation.template_id <= 0) creation.template_id = int(models.size()) + 1;

    tm_model* next = nullptr;
    auto t = Clock::now();
    if (!check(tm_model_create(&image, !bin_mask.empty() ? &mi : nullptr, &creation, &next))) {
        std::printf("[Error] createTemplate failed: %s\n", tm_last_error());
        std::fflush(stdout);
        return false;
    }
    create_ms = elapsedMs(t);

    tm_create_options actual{};
    tm_model_get_options(next, &actual);

    size_t n_feat = 0;
    int mw = creation_image.cols, mh = creation_image.rows;
    tm_model_features(next, 0, nullptr, 0, &n_feat, &mw, &mh);

    ModelEntry entry;
    entry.handle = next;
    entry.template_image = creation_image.clone();
    entry.mask_image = bin_mask.clone();
    entry.create_params = actual;
    entry.num_features = n_feat;
    entry.width = mw;
    entry.height = mh;
    entry.enabled = update_existing ? models[active_model_idx].enabled : true;
    entry.model_from_template = true;
    if (update_existing) {
        entry.name = models[active_model_idx].name;
        entry.source_path = models[active_model_idx].source_path;
        if (models[active_model_idx].handle) tm_model_free(models[active_model_idx].handle);
        models[active_model_idx] = std::move(entry);
    } else {
        if (template_path[0] != 0 && !roi_enabled) {
            std::string base_name = fileBaseName(template_path);
            entry.name = base_name.empty() ? ("Model_" + std::to_string(models.size() + 1)) : base_name;
            entry.source_path = template_path;
        } else {
            entry.name = "Model_" + std::to_string(models.size() + 1);
            entry.source_path = roi_enabled ? (roi_type == 1 ? "(Rotated ROI)" : "(ROI Crop)") : "(Memory)";
        }
        models.push_back(std::move(entry));
        active_model_idx = int(models.size()) - 1;
    }
    pending_new_model = false;
    mask_painting = false;
    previewModel(active_model_idx);
    clearResults();

    std::printf("elapsed_time = %4lld ms\n", (long long)std::llround(create_ms));
    std::fflush(stdout);

    char buf[256];
    if (is_english) {
        std::snprintf(buf, sizeof buf, "Template %d x %d (%zu features), created in %.1f ms.",
                      creation_image.cols, creation_image.rows, n_feat, create_ms);
    } else {
        std::snprintf(buf, sizeof buf, "模板大小: %d X %d（%zu 个特征点），创建耗时 %.1f ms。",
                      creation_image.cols, creation_image.rows, n_feat, create_ms);
    }
    status = buf;
    return true;
}

bool Client::match() {
    if (!model) {
        status = tr("Please create or load a template model first.", "请先创建模板或加载模板模型。");
        return false;
    }
    if (scene.empty()) {
        status = tr("Please load a test scene image first.", "请先加载待测图像。");
        return false;
    }
    threads = std::max(1, threads);
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    tm_image image{scene.data, scene.cols, scene.rows, scene.step};
    tm_results* next = nullptr;
    auto t = Clock::now();
    auto options = finding;
    if (!overlay_judge) options.max_overlap = 1.0f;
    if (!check(tm_find(model, &image, &options, &next))) return false;
    match_ms = elapsedMs(t);

    clearResults();
    results = next;

    for (size_t i = 0; i < tm_results_count(results); ++i) {
        tm_match row{};
        if (!check(tm_results_get(results, i, &row))) return false;
        rows.push_back(row);
        row_labels.push_back(0);
        row_pool_indices.push_back(active_model_idx);

        size_t n = 0;
        if (!check(tm_results_details(results, i, nullptr, 0, &n))) return false;
        std::vector<tm_detail> d(n);
        if (n > 0 && !check(tm_results_details(results, i, d.data(), n, &n))) return false;
        details.push_back(std::move(d));

        size_t nc = 0;
        if (check(tm_results_contour(results, i, nullptr, 0, &nc)) && nc > 0) {
            contours.emplace_back(nc);
            tm_results_contour(results, i, contours.back().data(), nc, &nc);
        } else {
            contours.emplace_back();
        }

        size_t nb = 0;
        if (check(tm_results_bounding_box(results, i, nullptr, 0, &nb)) && nb > 0) {
            bounding_boxes.emplace_back(nb);
            tm_results_bounding_box(results, i, bounding_boxes.back().data(), nb, &nb);
        } else {
            bounding_boxes.emplace_back();
        }
    }

    std::printf("elapsed_time = %4lld ms\n", (long long)std::llround(match_ms));
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& m = rows[i];
        if (finding.subpixel_mode > 0) {
            std::printf("i = %3zu, x = %10.3f, y = %10.3f, angle = %8.3f, scale = %8.3f, scale2 = %8.3f, score = %5.3f\n",
                        i + 1, m.x, m.y, m.angle_deg, m.scale_y, m.scale_x, m.score);
        } else {
            std::printf("i = %3zu, x = %5d, y = %5d, angle = %8.3f, scale = %8.3f, scale2 = %8.3f, score = %5.3f\n",
                        i + 1, int(std::lround(m.x)), int(std::lround(m.y)),
                        m.angle_deg, m.scale_y, m.scale_x, m.score);
        }
    }
    std::fflush(stdout);

    annotate();
    char buf[256];
    if (is_english) {
        std::snprintf(buf, sizeof buf, "Search image: %d X %d, took %.1f ms. Found: %zu.",
                      scene.cols, scene.rows, match_ms, rows.size());
    } else {
        std::snprintf(buf, sizeof buf, "待测图大小: %d X %d，查找耗时: %.1f ms，找到目标: %zu 个。",
                      scene.cols, scene.rows, match_ms, rows.size());
    }
    status = buf;
    return true;
}

bool Client::multiMatch() {
    if (models.empty()) {
        status = tr("Please create or load at least one template model first.", "请先创建或加载至少一个模板模型。");
        return false;
    }
    if (scene.empty()) {
        status = tr("Please load a test scene image first.", "请先加载待测图像。");
        return false;
    }

    std::vector<const tm_model*> enabled_handles;
    std::vector<int> enabled_pool_indices;
    for (size_t i = 0; i < models.size(); ++i) {
        if (models[i].enabled && models[i].handle) {
            enabled_handles.push_back(models[i].handle);
            enabled_pool_indices.push_back(int(i));
        }
    }
    if (enabled_handles.empty()) {
        status = tr("No enabled models in pool.", "模型池中无勾选参与匹配的模板。");
        return false;
    }

    threads = std::max(1, threads);
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    tm_image image{scene.data, scene.cols, scene.rows, scene.step};
    tm_results* next = nullptr;
    auto t = Clock::now();
    auto options = finding;
    if (!overlay_judge) options.max_overlap = 1.0f;
    if (!check(tm_find_models(enabled_handles.data(), enabled_handles.size(), &image, nullptr, &options, &next))) {
        return false;
    }
    match_ms = elapsedMs(t);

    clearResults();
    results = next;

    for (size_t i = 0; i < tm_results_count(results); ++i) {
        tm_match row{};
        if (!check(tm_results_get(results, i, &row))) return false;
        int m_idx = 0;
        tm_results_model_index(results, i, &m_idx);
        m_idx = std::max(0, std::min(int(enabled_pool_indices.size()) - 1, m_idx));
        int pool_idx = enabled_pool_indices[m_idx];

        rows.push_back(row);
        row_labels.push_back(m_idx);
        row_pool_indices.push_back(pool_idx);

        size_t n = 0;
        if (!check(tm_results_details(results, i, nullptr, 0, &n))) return false;
        std::vector<tm_detail> d(n);
        if (n > 0 && !check(tm_results_details(results, i, d.data(), n, &n))) return false;
        details.push_back(std::move(d));

        size_t nc = 0;
        if (check(tm_results_contour(results, i, nullptr, 0, &nc)) && nc > 0) {
            contours.emplace_back(nc);
            tm_results_contour(results, i, contours.back().data(), nc, &nc);
        } else {
            contours.emplace_back();
        }

        size_t nb = 0;
        if (check(tm_results_bounding_box(results, i, nullptr, 0, &nb)) && nb > 0) {
            bounding_boxes.emplace_back(nb);
            tm_results_bounding_box(results, i, bounding_boxes.back().data(), nb, &nb);
        } else {
            bounding_boxes.emplace_back();
        }
    }

    std::printf("elapsed_time = %4lld ms\n", (long long)std::llround(match_ms));
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& m = rows[i];
        if (finding.subpixel_mode > 0) {
            std::printf("i = %3zu, x = %10.3f, y = %10.3f, angle = %8.3f, scale = %8.3f, scale2 = %8.3f, score = %5.3f\n",
                        i + 1, m.x, m.y, m.angle_deg, m.scale_y, m.scale_x, m.score);
        } else {
            std::printf("i = %3zu, x = %5d, y = %5d, angle = %8.3f, scale = %8.3f, scale2 = %8.3f, score = %5.3f\n",
                        i + 1, int(std::lround(m.x)), int(std::lround(m.y)),
                        m.angle_deg, m.scale_y, m.scale_x, m.score);
        }
    }
    std::fflush(stdout);

    annotate();
    char buf[256];
    if (is_english) {
        std::snprintf(buf, sizeof buf, "Multi-model (%zu models) took %.1f ms. Found: %zu.",
                      enabled_handles.size(), match_ms, rows.size());
    } else {
        std::snprintf(buf, sizeof buf, "多模板匹配（%zu 个模型）用时 %.1f ms，找到目标: %zu 个。",
                      enabled_handles.size(), match_ms, rows.size());
    }
    status = buf;
    return true;
}

void Client::setRoiRect(int x, int y, int w, int h, float angle_deg) {
    roi[0] = x;
    roi[1] = y;
    roi[2] = w;
    roi[3] = h;
    roi_angle = angle_deg;
    roi_type = (std::abs(angle_deg) >= 1e-3f) ? 1 : 0;
    roi_enabled = (w > 0 && h > 0 && !tpl.empty() &&
                   !(x == 0 && y == 0 && w == tpl.cols && h == tpl.rows && std::abs(angle_deg) < 1e-3f));
}

bool Client::saveRoiImageTo(const std::string& filepath) {
    std::string clean = trimString(filepath);
    if (clean.empty()) return false;
    const cv::Mat& base = !tpl_raw.empty() ? tpl_raw : tpl;
    if (base.empty() || !roi_enabled || roi[2] <= 0 || roi[3] <= 0) {
        status = tr("Please draw a template ROI first.", "请先勾选并绘制 ROI 区域后再保存原始模板图。");
        return false;
    }
    cv::Mat roi_img;
    cv::Rect r(roi[0], roi[1], roi[2], roi[3]);
    if (roi_type == 1 && std::abs(roi_angle) >= 1e-3f) {
        int out_w = std::max(4, r.width);
        int out_h = std::max(4, r.height);
        cv::Point2f c(r.x + r.width * 0.5f, r.y + r.height * 0.5f);
        cv::Mat M = cv::getRotationMatrix2D(c, roi_angle, 1.0);
        M.at<double>(0, 2) += out_w * 0.5 - c.x;
        M.at<double>(1, 2) += out_h * 0.5 - c.y;
        cv::Scalar borderVal = base.channels() >= 3 ? cv::Scalar(0, 0, 0, 0) : cv::Scalar(0);
        cv::warpAffine(base, roi_img, M, cv::Size(out_w, out_h), cv::INTER_LINEAR, cv::BORDER_CONSTANT, borderVal);
    } else {
        r &= cv::Rect(0, 0, base.cols, base.rows);
        if (r.width > 0 && r.height > 0) roi_img = base(r).clone();
    }
    if (roi_img.empty()) {
        status = tr("ROI is outside the template image.", "ROI 超出模板图像范围。");
        return false;
    }
    if (!cv::imwrite(clean, roi_img)) {
        status = std::string(tr("Failed to save ROI template image: ", "保存 ROI 原始模板图失败: ")) + clean;
        return false;
    }
    status = std::string(tr("Saved raw ROI template image: ", "已保存 ROI 原始模板图: ")) + clean;
    return true;
}

void Client::saveRoiImage() {
    const cv::Mat& base = !tpl_raw.empty() ? tpl_raw : tpl;
    if (base.empty() || !roi_enabled || roi[2] <= 0 || roi[3] <= 0) {
        status = tr("Please draw a template ROI first.", "请先勾选并绘制 ROI 区域后再保存原始模板图。");
        return;
    }
    std::string def_path = "roi_template.png";
    if (template_path[0] != 0) {
        std::string dir = fileDirPath(template_path);
        std::string stem = fileBaseName(template_path);
        def_path = dir + "/" + (stem.empty() ? "template" : stem) + "_roi.png";
    }
#ifndef _WIN32
    if (!hasLinuxNativeDialogTool()) {
        pathCopy(roi_save_path, sizeof roi_save_path, def_path);
        show_save_roi_modal = true;
        return;
    }
#endif
    char save_p[2048]{};
    if (saveFileDialog(save_p, sizeof save_p, def_path.c_str(), false) && save_p[0] != 0) {
        saveRoiImageTo(save_p);
    }
}

void Client::resetRoiAngle() {
    roi_angle = 0.0f;
    status = tr("ROI angle reset to 0 deg.", "旋转 ROI 角度已归零。");
}

void Client::clearRoi() {
    roi_enabled = false;
    roi_angle = 0.0f;
    status = tr("ROI cleared.", "当前 ROI 已清除。");
}

void Client::annotate() {
    if (scene.empty()) return;
    cv::cvtColor(scene, rendered, cv::COLOR_GRAY2BGR);
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        int lbl = (i < row_labels.size()) ? row_labels[i] : 0;
        cv::Scalar matched_col = labelColorBGR(lbl);

        if (show_min_envelope && i < bounding_boxes.size() && bounding_boxes[i].size() >= 4) {
            std::vector<cv::Point> blue_poly;
            for (size_t k = 0; k < 4; ++k) {
                blue_poly.push_back({cvRound(bounding_boxes[i][k].x), cvRound(bounding_boxes[i][k].y)});
            }
            cv::polylines(rendered, blue_poly, true, cv::Scalar(255, 0, 0), std::max(1, line_width), cv::LINE_AA);
        }

        if (show_bounding_box && !contours[i].empty() && contours[i].size() >= 4) {
            std::vector<cv::Point> poly;
            for (const auto& pt : contours[i]) {
                poly.push_back({cvRound(pt.x), cvRound(pt.y)});
            }
            cv::polylines(rendered, poly, true, cv::Scalar(0, 0, 255), std::max(1, line_width), cv::LINE_AA);
            cv::Point from((poly[0].x + poly[3].x) / 2, (poly[0].y + poly[3].y) / 2);
            cv::Point to((poly[1].x + poly[2].x) / 2, (poly[1].y + poly[2].y) / 2);
            double len = cv::norm(to - from);
            if (len > 1e-3) {
                cv::arrowedLine(rendered, from, to, cv::Scalar(0, 0, 255), std::max(1, line_width),
                                cv::LINE_AA, 0, std::min(0.25, 12.0 / len));
            }
        }

        // 1.5 绘制重叠判定框（亮绿色虚线矩形）
        if (show_overlap_box && overlay_judge && !contours[i].empty() && contours[i].size() >= 4) {
            float ratio = std::clamp(finding.max_overlap, 0.01f, 1.0f);
            cv::Point2f center(row.x, row.y);
            std::vector<cv::Point2f> ov_pts(4);
            for (size_t k = 0; k < 4; ++k) {
                ov_pts[k].x = center.x + ratio * (contours[i][k].x - center.x);
                ov_pts[k].y = center.y + ratio * (contours[i][k].y - center.y);
            }
            const float dash_len = 6.0f, gap_len = 4.0f, step = dash_len + gap_len;
            for (size_t k = 0; k < 4; ++k) {
                cv::Point2f p1 = ov_pts[k];
                cv::Point2f p2 = ov_pts[(k + 1) % 4];
                cv::Point2f diff = p2 - p1;
                float len = static_cast<float>(cv::norm(diff));
                if (len < 1e-3f) continue;
                cv::Point2f dir = diff / len;
                for (float d = 0.0f; d < len; d += step) {
                    float d_end = std::min(d + dash_len, len);
                    cv::line(rendered, p1 + dir * d, p1 + dir * d_end, cv::Scalar(0, 255, 0), std::max(1, line_width), cv::LINE_AA);
                }
            }
        }

        if (show_features) {
            for (const auto& d : details[i]) {
                cv::Point2f c(d.x, d.y), t(-d.dy * 0.4f, d.dx * 0.4f);
                cv::Scalar col = d.score >= 0.8f
                    ? ((lbl == 0) ? cv::Scalar(0, 255, 0) : matched_col)
                    : (d.score >= 0.4f ? cv::Scalar(0, 255, 255) : cv::Scalar(0, 0, 255));
                cv::line(rendered, c - t, c + t, col, std::max(1, line_width), cv::LINE_AA);
            }
        }

        if (show_cross_axes) {
            cv::Point2f center(row.x, row.y);
            int R = 8;
            cv::Scalar markCol(0, 0, 255);
            cv::ellipse(rendered, {cvRound(center.x), cvRound(center.y)}, {R, R}, 0, 270, 360, markCol, -1, cv::LINE_AA);
            cv::circle(rendered, {cvRound(center.x), cvRound(center.y)}, R, markCol, std::max(1, line_width), cv::LINE_AA);
        }

        if ((show_match_index || show_match_score) && !contours[i].empty() && contours[i].size() >= 4) {
            int p_idx = (i < row_pool_indices.size()) ? row_pool_indices[i] : active_model_idx;
            int tpl_id = row.template_id > 0 ? row.template_id : (p_idx >= 0 && p_idx < int(models.size()) && models[p_idx].create_params.template_id > 0 ? models[p_idx].create_params.template_id : (p_idx >= 0 ? p_idx + 1 : 1));

            char label[64];
            if (show_match_index && show_match_score) {
                std::snprintf(label, sizeof(label), "%d,%zu,%.3f", tpl_id, i + 1, row.score);
            } else if (show_match_index) {
                std::snprintf(label, sizeof(label), "%d,%zu", tpl_id, i + 1);
            } else {
                std::snprintf(label, sizeof(label), "%d,%.3f", tpl_id, row.score);
            }

            cv::Point2f p0(contours[i][0].x, contours[i][0].y);
            cv::Point2f p1(contours[i][1].x, contours[i][1].y);
            cv::Point2f p3(contours[i][3].x, contours[i][3].y);

            cv::Point2f u = p1 - p0;
            float len_u = float(cv::norm(u));
            if (len_u > 1e-4f) u /= len_u; else u = cv::Point2f(1.0f, 0.0f);

            cv::Point2f v = p0 - p3;
            float len_v = float(cv::norm(v));
            if (len_v > 1e-4f) v /= len_v; else v = cv::Point2f(-u.y, u.x);

            double fontScale = 0.55;
            int thickness = 1;
            int baseline = 0;
            cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);
            int pad_x = 4, pad_y = 2;
            int totalW = textSize.width + pad_x * 2;
            int totalH = textSize.height + baseline + pad_y * 2;

            cv::Mat patch(totalH, totalW, CV_8UC4, cv::Scalar(0, 0, 255, 80));
            cv::putText(patch, label, cv::Point(pad_x, pad_y + textSize.height), cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(0, 255, 255, 255), thickness, cv::LINE_AA);

            cv::Point2f srcTri[3] = { {0.f, float(totalH)}, {float(totalW), float(totalH)}, {0.f, 0.f} };
            cv::Point2f dstTri[3] = { p0, p0 + u * float(totalW), p0 + v * float(totalH) };
            cv::Mat M = cv::getAffineTransform(srcTri, dstTri);

            cv::Point2f D0 = p0;
            cv::Point2f D1 = p0 + u * float(totalW);
            cv::Point2f D2 = p0 + u * float(totalW) + v * float(totalH);
            cv::Point2f D3 = p0 + v * float(totalH);

            cv::Rect bbox = cv::boundingRect(std::vector<cv::Point2f>{D0, D1, D2, D3});
            bbox &= cv::Rect(0, 0, rendered.cols, rendered.rows);
            if (bbox.width > 0 && bbox.height > 0) {
                cv::Mat subM = M.clone();
                subM.at<double>(0, 2) -= bbox.x;
                subM.at<double>(1, 2) -= bbox.y;
                cv::Mat warpedPatch;
                cv::warpAffine(patch, warpedPatch, subM, bbox.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0, 0));
                for (int y = 0; y < bbox.height; ++y) {
                    const auto* wp = warpedPatch.ptr<cv::Vec4b>(y);
                    auto* rp = rendered.ptr<cv::Vec3b>(bbox.y + y);
                    for (int x = 0; x < bbox.width; ++x) {
                        uint8_t a = wp[x][3];
                        if (a > 0) {
                            float alpha = a / 255.0f;
                            rp[bbox.x + x][0] = static_cast<uint8_t>(rp[bbox.x + x][0] * (1.0f - alpha) + wp[x][0] * alpha);
                            rp[bbox.x + x][1] = static_cast<uint8_t>(rp[bbox.x + x][1] * (1.0f - alpha) + wp[x][1] * alpha);
                            rp[bbox.x + x][2] = static_cast<uint8_t>(rp[bbox.x + x][2] * (1.0f - alpha) + wp[x][2] * alpha);
                        }
                    }
                }
            }
        }
    }
}

bool Client::save(const std::string& image, const std::string& csv) {
    try {
        if (!results) {
            status = tr("Run matching before saving results.", "请在导出前先执行匹配。");
            return false;
        }
        if (!image.empty()) {
            if (!cv::imwrite(image, rendered)) {
                throw std::runtime_error(tr("Cannot write result image", "无法保存结果图像"));
            }
        }
        if (!csv.empty()) {
            std::ofstream out(csv);
            out << std::setprecision(9)
                << "index,model_index,model_name,template_id,x,y,angle_deg,scale,score,visible_ratio,matched_ratio\n";
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& m = rows[i];
                int pool_idx = (i < row_pool_indices.size()) ? row_pool_indices[i] : 0;
                std::string m_name = (pool_idx >= 0 && pool_idx < int(models.size())) ? models[pool_idx].name : "";
                out << (i + 1) << ',' << (pool_idx + 1) << ",\"" << m_name << "\"," << m.template_id << ','
                    << m.x << ',' << m.y << ',' << m.angle_deg << ',' << m.scale_x << ',' << m.score << ','
                    << m.visible_ratio << ',' << m.matched_ratio << '\n';
            }
            if (!out) throw std::runtime_error(tr("Cannot write CSV", "无法写入 CSV 文件"));
        }
        status = tr("Exported result image and CSV.", "已导出结果图像与 CSV。");
        return true;
    } catch (const std::exception& e) {
        status = e.what();
        return false;
    }
}

void Client::upload(unsigned int& texture, const cv::Mat& image) {
    if (image.empty()) return;
    cv::Mat rgba;
    if (image.channels() == 1) cv::cvtColor(image, rgba, cv::COLOR_GRAY2RGBA);
    else if (image.channels() == 3) cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
    else rgba = image;

    if (!texture) glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, smooth ? GL_LINEAR : GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, smooth ? GL_LINEAR : GL_NEAREST);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, rgba.cols, rgba.rows, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data);
}

void Client::imageView(const char* title_en, const char* title_zh, unsigned int texture,
                       const cv::Mat& image, bool is_template_pane, ImageViewport& view) {
    ImGui::BeginChild(title_en, ImVec2(0, 0), ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    const cv::Mat pixels = image;
    if (pixels.empty()) {
        ImVec2 avail = ImGui::GetContentRegionAvail();
        ImVec2 origin = ImGui::GetCursorScreenPos();
        auto* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(origin, ImVec2(origin.x + avail.x, origin.y + avail.y), IM_COL32(24, 24, 24, 255));
        const char* empty_msg = tr("Please select a source or template image", "请选择源图像或模板图像");
        ImVec2 ts = ImGui::CalcTextSize(empty_msg);
        draw->AddText(ImVec2(origin.x + (avail.x - ts.x) * 0.5f, origin.y + (avail.y - ts.y) * 0.5f),
                      IM_COL32(150, 150, 150, 255), empty_msg);
        ImGui::EndChild();
        return;
    }

    ImGui::Text("%s | %d x %d", tr(title_en, title_zh), pixels.cols, pixels.rows);
    ImGui::SameLine();
    if (ImGui::SmallButton(tr("Fit", "自适应"))) view.fit_pending = true;
    ImGui::SameLine();
    bool one_to_one = ImGui::SmallButton("1:1");
    ImGui::SameLine();
    ImGui::Text("%.2fx", view.zoom);

    ImVec2 size = ImGui::GetContentRegionAvail();
    size.x = std::max(1.f, size.x);
    size.y = std::max(1.f, size.y);
    view.canvas_width = size.x;
    view.canvas_height = size.y;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    if (view.fit_pending) view.fit(pixels.cols, pixels.rows, size.x, size.y);
    if (one_to_one) view.zoomAt(1.0, size.x * 0.5, size.y * 0.5);

    ImGui::InvisibleButton("Canvas", size,
                           ImGuiButtonFlags_MouseButtonLeft |
                           ImGuiButtonFlags_MouseButtonMiddle |
                           ImGuiButtonFlags_MouseButtonRight);
    const bool hovered = ImGui::IsItemHovered(), active = ImGui::IsItemActive();
    auto& io = ImGui::GetIO();
    double mx = io.MousePos.x - origin.x, my = io.MousePos.y - origin.y;
    const int layer = (is_template_pane && template_display != 0 && !preview_image.empty()) ? preview_level : 0;
    const bool select_tpl_roi = roi_enabled && is_template_pane && layer == 0 &&
                                (template_display == 0 || preview_image.empty()) && !mask_erase_mode;
    const bool select_search_roi = !is_template_pane && finding.roi_enabled != 0;

    if (hovered && io.MouseWheel != 0) view.zoomAt(view.zoom * std::pow(1.2, io.MouseWheel), mx, my);
    if (hovered && ImGui::IsMouseDoubleClicked(0)) {
        view.fit(pixels.cols, pixels.rows, size.x, size.y);
    } else if ((hovered || active) &&
               (ImGui::IsMouseDragging(1) || ImGui::IsMouseDragging(2) ||
                (!select_tpl_roi && !select_search_roi && !mask_erase_mode && ImGui::IsMouseDragging(0)))) {
        view.pan_x += io.MouseDelta.x;
        view.pan_y += io.MouseDelta.y;
    }

    double image_x = view.imageX(mx), image_y = view.imageY(my);
    auto point = [&](double x, double y) {
        return ImVec2(float(origin.x + view.pan_x + x * view.zoom),
                      float(origin.y + view.pan_y + y * view.zoom));
    };

    if (is_template_pane && mask_erase_mode && (hovered || active) && ImGui::IsMouseDown(0) && !pixels.empty()) {
        if (mask.empty() || mask.size() != pixels.size()) {
            if (!mask.empty()) {
                cv::Mat resized;
                cv::resize(mask, resized, pixels.size(), 0, 0, cv::INTER_NEAREST);
                mask = resized;
            } else {
                mask = cv::Mat(pixels.size(), CV_8UC1, cv::Scalar(255));
            }
        }
        cv::Point cur_pt(static_cast<int>(std::round(image_x)), static_cast<int>(std::round(image_y)));
        const cv::Scalar paint_val(mask_restore_mode ? 254 : 0);
        const int r = std::max(1, mask_brush_radius);
        if (mask_painting) {
            cv::line(mask, mask_last_pt, cur_pt, paint_val, r * 2, cv::LINE_8);
        }
        cv::circle(mask, cur_pt, r, paint_val, -1);
        mask_last_pt = cur_pt;
        mask_painting = true;
    } else if (is_template_pane) {
        mask_painting = false;
    }

    if (select_tpl_roi) {
        float cx = roi[0] + roi[2] * 0.5f, cy = roi[1] + roi[3] * 0.5f;
        float rad = roi_angle * 3.14159265358979323846f / 180.f;
        float cos_a = std::cos(rad), sin_a = std::sin(rad);
        float hh = roi[3] * 0.5f;
        ImVec2 cw = point(cx, cy);
        ImVec2 top_mid_w = point(cx + hh * sin_a, cy - hh * cos_a);
        float sdx = top_mid_w.x - cw.x, sdy = top_mid_w.y - cw.y;
        float slen = std::hypot(sdx, sdy);
        float ux = (slen > 1e-3f) ? (sdx / slen) : 0.f, uy = (slen > 1e-3f) ? (sdy / slen) : -1.f;
        ImVec2 rot_handle_w(top_mid_w.x + ux * 28.f, top_mid_w.y + uy * 28.f);

        if (hovered && ImGui::IsMouseClicked(0)) {
            if (roi_type == 1 && roi[2] >= 4 && roi[3] >= 4 &&
                std::hypot(io.MousePos.x - rot_handle_w.x, io.MousePos.y - rot_handle_w.y) <= 14.f) {
                roi_drag_mode = 3;
            } else if (roi[2] >= 4 && roi[3] >= 4) {
                double dx = image_x - cx, dy = image_y - cy;
                double lx = dx * cos_a + dy * sin_a, ly = -dx * sin_a + dy * cos_a;
                if (std::abs(lx) <= roi[2] * 0.4f && std::abs(ly) <= roi[3] * 0.4f) {
                    roi_drag_mode = 2;
                    roi_drag_start_mx = image_x;
                    roi_drag_start_my = image_y;
                    for (int k = 0; k < 4; ++k) roi_drag_start_rect[k] = roi[k];
                } else {
                    roi_drag_mode = 1;
                    roi_start_x = std::max(0.0, std::min(double(pixels.cols - 1), image_x));
                    roi_start_y = std::max(0.0, std::min(double(pixels.rows - 1), image_y));
                }
            } else {
                roi_drag_mode = 1;
                roi_start_x = std::max(0.0, std::min(double(pixels.cols - 1), image_x));
                roi_start_y = std::max(0.0, std::min(double(pixels.rows - 1), image_y));
            }
            show_template_features = false;
        }
        if (active && ImGui::IsMouseDragging(0)) {
            if (roi_drag_mode == 3) {
                double dx = image_x - cx, dy = image_y - cy;
                float ang = float(std::atan2(dx, -dy) * 180.0 / 3.14159265358979323846);
                if (io.KeyShift) ang = std::round(ang / 15.f) * 15.f;
                roi_angle = ang;
            } else if (roi_drag_mode == 2) {
                int dxi = int(std::round(image_x - roi_drag_start_mx));
                int dyi = int(std::round(image_y - roi_drag_start_my));
                roi[0] = std::max(0, std::min(pixels.cols - roi_drag_start_rect[2], roi_drag_start_rect[0] + dxi));
                roi[1] = std::max(0, std::min(pixels.rows - roi_drag_start_rect[3], roi_drag_start_rect[1] + dyi));
            } else {
                double x = std::max(0.0, std::min(double(pixels.cols), image_x));
                double y = std::max(0.0, std::min(double(pixels.rows), image_y));
                roi[0] = int(std::floor(std::min(x, roi_start_x)));
                roi[1] = int(std::floor(std::min(y, roi_start_y)));
                roi[2] = std::max(1, int(std::ceil(std::max(x, roi_start_x))) - roi[0]);
                roi[3] = std::max(1, int(std::ceil(std::max(y, roi_start_y))) - roi[1]);
            }
        }
        if (ImGui::IsMouseReleased(0) && roi_drag_mode != 0) roi_drag_mode = 0;
    }

    if (select_search_roi) {
        if (hovered && ImGui::IsMouseClicked(0)) {
            search_roi_drag_mode = 1;
            search_roi_start_x = std::max(0.0, std::min(double(pixels.cols - 1), image_x));
            search_roi_start_y = std::max(0.0, std::min(double(pixels.rows - 1), image_y));
        }
        if (active && ImGui::IsMouseDragging(0) && search_roi_drag_mode == 1) {
            double x = std::max(0.0, std::min(double(pixels.cols), image_x));
            double y = std::max(0.0, std::min(double(pixels.rows), image_y));
            finding.roi_x = int(std::floor(std::min(x, search_roi_start_x)));
            finding.roi_y = int(std::floor(std::min(y, search_roi_start_y)));
            finding.roi_w = std::max(1, int(std::ceil(std::max(x, search_roi_start_x))) - finding.roi_x);
            finding.roi_h = std::max(1, int(std::ceil(std::max(y, search_roi_start_y))) - finding.roi_y);
        }
        if (ImGui::IsMouseReleased(0)) search_roi_drag_mode = 0;
    }

    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(origin, ImVec2(origin.x + size.x, origin.y + size.y), true);
    draw->AddRectFilled(origin, ImVec2(origin.x + size.x, origin.y + size.y), IM_COL32(24, 24, 24, 255));
    draw->AddImage((ImTextureID)(intptr_t)texture, point(0, 0), point(pixels.cols, pixels.rows));

    if (hovered && is_template_pane && mask_erase_mode) {
        float screen_r = float(mask_brush_radius * view.zoom);
        ImU32 fill_col = mask_restore_mode ? IM_COL32(0, 190, 255, 38) : IM_COL32(255, 55, 55, 38);
        ImU32 ring_col = mask_restore_mode ? IM_COL32(0, 190, 255, 235) : IM_COL32(255, 55, 55, 235);
        draw->AddCircleFilled(io.MousePos, screen_r, fill_col, 32);
        draw->AddCircle(io.MousePos, screen_r, ring_col, 32, 2.0f);
    }

    int x0 = std::max(0, int(std::floor(view.imageX(0))));
    int x1 = std::min(pixels.cols, int(std::ceil(view.imageX(size.x))));
    int y0 = std::max(0, int(std::floor(view.imageY(0))));
    int y1 = std::min(pixels.rows, int(std::ceil(view.imageY(size.y))));

    if (pixel_grid && view.zoom >= 8) {
        for (int x = x0; x <= x1; ++x) draw->AddLine(point(x, y0), point(x, y1), IM_COL32(160, 170, 180, 85));
        for (int y = y0; y <= y1; ++y) draw->AddLine(point(x0, y), point(x1, y), IM_COL32(160, 170, 180, 85));
        if (view.zoom >= 40) {
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    char val_str[8];
                    unsigned gray = pixels.channels() == 1
                        ? pixels.at<unsigned char>(y, x)
                        : pixels.at<cv::Vec3b>(y, x)[1];
                    std::snprintf(val_str, sizeof val_str, "%u", gray);
                    ImVec2 at = point(x + 0.5, y + 0.5), ts = ImGui::CalcTextSize(val_str);
                    at.x -= ts.x * 0.5f;
                    at.y -= ts.y * 0.5f;
                    draw->AddText(at, gray > 127 ? IM_COL32(0, 0, 0, 255) : IM_COL32(255, 255, 255, 255), val_str);
                }
            }
        }
    }

    // 模板特征：切向线段 + 中心点（被蒙版擦除的特征在创建模板前以暗红色显示）
    if (is_template_pane && show_template_features && template_display != 0 && !preview_image.empty()) {
        const bool has_mask = (!mask.empty() && preview_level == 0 && mask.size() == pixels.size());
        for (const auto& f : features) {
            if (f.x < x0 - 1 || f.x > x1 + 1 || f.y < y0 - 1 || f.y > y1 + 1) continue;
            bool erased_pt = false;
            if (has_mask) {
                int fx = static_cast<int>(std::round(f.x));
                int fy = static_cast<int>(std::round(f.y));
                if (fx >= 0 && fx < mask.cols && fy >= 0 && fy < mask.rows && mask.at<uchar>(fy, fx) <= 127) {
                    erased_pt = true;
                }
            }
            ImU32 fcol = erased_pt ? IM_COL32(255, 85, 85, 150) : IM_COL32(0, 255, 0, 255);
            ImVec2 p = point(f.x, f.y);
            draw->AddCircleFilled(p, view.zoom >= 8 ? 2.0f : 1.1f, fcol, 8);
            draw->AddLine(point(f.x - f.dy * 0.4, f.y + f.dx * 0.4),
                          point(f.x + f.dy * 0.4, f.y - f.dx * 0.4),
                          fcol, float(std::max(1, line_width)));
        }
    }

    // 匹配覆盖层：蓝色紧密外接矩形 + 红色框架与方向箭头 + 彩色切向线段与中心点
    if (!is_template_pane) {
        if (finding.roi_enabled && finding.roi_w > 0 && finding.roi_h > 0) {
            ImVec2 tl = point(finding.roi_x, finding.roi_y);
            ImVec2 br = point(finding.roi_x + finding.roi_w, finding.roi_y + finding.roi_h);
            draw->AddRect(tl, br, IM_COL32(255, 210, 0, 230), 0.f, 0, 1.8f);
        }

        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& m = rows[i];
            int lbl = (i < row_labels.size()) ? row_labels[i] : 0;
            ImU32 matched_col = labelColorImU32(lbl);
            bool is_sel = (int(i) == selected_match_row);

            if (show_min_envelope && i < bounding_boxes.size() && bounding_boxes[i].size() >= 4) {
                ImVec2 bpts[4];
                for (int k = 0; k < 4; ++k) {
                    bpts[k] = point(bounding_boxes[i][k].x, bounding_boxes[i][k].y);
                }
                draw->AddPolyline(bpts, 4, IM_COL32(0, 120, 255, 255), ImDrawFlags_Closed,
                                  float(std::max(1, line_width)));
            }

            if (show_bounding_box && !contours[i].empty() && contours[i].size() >= 4) {
                ImVec2 pts[4];
                for (int k = 0; k < 4; ++k) {
                    pts[k] = point(contours[i][k].x, contours[i][k].y);
                }
                ImU32 box_col = is_sel ? IM_COL32(255, 230, 0, 255) : IM_COL32(255, 0, 0, 255);
                draw->AddPolyline(pts, 4, box_col, ImDrawFlags_Closed,
                                  float(std::max(1, line_width) + (is_sel ? 1 : 0)));
                ImVec2 from((pts[0].x + pts[3].x) * 0.5f, (pts[0].y + pts[3].y) * 0.5f);
                ImVec2 to((pts[1].x + pts[2].x) * 0.5f, (pts[1].y + pts[2].y) * 0.5f);
                double dx = to.x - from.x, dy = to.y - from.y, len = std::hypot(dx, dy);
                if (len > 1e-3) {
                    draw->AddLine(from, to, box_col, float(std::max(1, line_width)));
                    double head = std::min(len * 0.25, 10.0 * view.zoom);
                    double ux = dx / len, uy = dy / len;
                    draw->AddLine(to, ImVec2(float(to.x - head * (ux * 0.8 - uy * 0.6)),
                                             float(to.y - head * (uy * 0.8 + ux * 0.6))),
                                  box_col, float(std::max(1, line_width)));
                    draw->AddLine(to, ImVec2(float(to.x - head * (ux * 0.8 + uy * 0.6)),
                                             float(to.y - head * (uy * 0.8 - ux * 0.6))),
                                  box_col, float(std::max(1, line_width)));
                }
            }

            // 1.5 绘制重叠判定框（亮绿色虚线矩形）
            if (show_overlap_box && overlay_judge && !contours[i].empty() && contours[i].size() >= 4) {
                float ratio = std::clamp(finding.max_overlap, 0.01f, 1.0f);
                ImVec2 center = ImVec2(m.x, m.y);
                ImVec2 ov_pts[4];
                for (int k = 0; k < 4; ++k) {
                    float cx = contours[i][k].x;
                    float cy = contours[i][k].y;
                    float ov_x = center.x + ratio * (cx - center.x);
                    float ov_y = center.y + ratio * (cy - center.y);
                    ov_pts[k] = point(ov_x, ov_y);
                }
                const float dash_len = 6.0f, gap_len = 4.0f, step = dash_len + gap_len;
                for (int k = 0; k < 4; ++k) {
                    ImVec2 p1 = ov_pts[k];
                    ImVec2 p2 = ov_pts[(k + 1) % 4];
                    float dx = p2.x - p1.x;
                    float dy = p2.y - p1.y;
                    float len = std::hypot(dx, dy);
                    if (len < 1e-3f) continue;
                    float ux = dx / len, uy = dy / len;
                    for (float d = 0.0f; d < len; d += step) {
                        float d_end = std::min(d + dash_len, len);
                        draw->AddLine(ImVec2(p1.x + ux * d, p1.y + uy * d),
                                      ImVec2(p1.x + ux * d_end, p1.y + uy * d_end),
                                      IM_COL32(0, 255, 0, 255), float(std::max(1, line_width)));
                    }
                }
            }

            if (show_features) {
                const float segScale = std::max(0.2f, 0.4f * m.scale_x);
                for (const auto& d : details[i]) {
                    float tx = -d.dy * segScale, ty = d.dx * segScale;
                    ImU32 col = d.score >= 0.8f
                        ? ((lbl == 0) ? IM_COL32(0, 255, 0, 255) : matched_col)
                        : (d.score >= 0.4f ? IM_COL32(255, 255, 0, 255) : IM_COL32(255, 0, 0, 255));
                    draw->AddLine(point(d.x - tx, d.y - ty), point(d.x + tx, d.y + ty),
                                  col, float(std::max(1, line_width)));
                    if (view.zoom * m.scale_x >= 4.0) {
                        draw->AddCircleFilled(point(d.x, d.y), view.zoom >= 8 ? 2.0f : 1.2f, col, 8);
                    }
                }
            }

            if (show_cross_axes) {
                ImVec2 center = point(m.x, m.y);
                float R = std::max(6.0f, float(8.0f * view.zoom));
                ImU32 markCol = is_sel ? IM_COL32(255, 230, 0, 255) : IM_COL32(255, 0, 0, 255);
                draw->PathLineTo(center);
                draw->PathArcTo(center, R, -3.14159265f * 0.5f, 0.0f, 16);
                draw->PathFillConvex(markCol);
                draw->AddCircle(center, R, markCol, 32, float(std::max(1, line_width)));
            }

            if ((show_match_index || show_match_score) && !contours[i].empty() && contours[i].size() >= 4) {
                int p_idx = (i < row_pool_indices.size()) ? row_pool_indices[i] : active_model_idx;
                int tpl_id = m.template_id > 0 ? m.template_id : (p_idx >= 0 && p_idx < int(models.size()) && models[p_idx].create_params.template_id > 0 ? models[p_idx].create_params.template_id : (p_idx >= 0 ? p_idx + 1 : 1));

                char label[64];
                if (show_match_index && show_match_score) {
                    std::snprintf(label, sizeof(label), "%d,%zu,%.3f", tpl_id, i + 1, m.score);
                } else if (show_match_index) {
                    std::snprintf(label, sizeof(label), "%d,%zu", tpl_id, i + 1);
                } else {
                    std::snprintf(label, sizeof(label), "%d,%.3f", tpl_id, m.score);
                }

                ImVec2 p0 = point(contours[i][0].x, contours[i][0].y);
                ImVec2 p1 = point(contours[i][1].x, contours[i][1].y);
                ImVec2 p3 = point(contours[i][3].x, contours[i][3].y);

                float dx = p1.x - p0.x, dy = p1.y - p0.y;
                float len_u = std::hypot(dx, dy);
                float ux = len_u > 1e-4f ? (dx / len_u) : 1.0f;
                float uy = len_u > 1e-4f ? (dy / len_u) : 0.0f;

                float nx = p0.x - p3.x, ny = p0.y - p3.y;
                float len_v = std::hypot(nx, ny);
                if (len_v > 1e-4f) { nx /= len_v; ny /= len_v; }
                else { nx = -uy; ny = ux; }

                float fontSize = std::max(12.f, float(15 * view.zoom));
                ImVec2 textSize = ImGui::GetFont()->CalcTextSizeA(fontSize, FLT_MAX, 0.0f, label);
                float padX = 4.0f, padY = 2.0f;
                float totalW = textSize.x + padX * 2.0f;
                float totalH = textSize.y + padY * 2.0f;

                ImVec2 bl = p0;
                ImVec2 br(p0.x + ux * totalW, p0.y + uy * totalW);
                ImVec2 tr(br.x + nx * totalH, br.y + ny * totalH);
                ImVec2 tl(bl.x + nx * totalH, bl.y + ny * totalH);

                ImU32 bg_col = is_sel ? IM_COL32(255, 230, 0, 80) : IM_COL32(255, 0, 0, 80);
                draw->AddQuadFilled(tl, tr, br, bl, bg_col);

                ImVec2 textPos(p0.x + ux * padX + nx * (totalH - padY), p0.y + uy * padX + ny * (totalH - padY));
                float angle_rad = std::atan2(uy, ux);

                int vtx_start = draw->VtxBuffer.Size;
                draw->AddText(ImGui::GetFont(), fontSize, textPos, IM_COL32(255, 255, 0, 255), label);
                int vtx_end = draw->VtxBuffer.Size;
                if (std::abs(angle_rad) > 1e-4f) {
                    float cos_a = std::cos(angle_rad), sin_a = std::sin(angle_rad);
                    for (int v = vtx_start; v < vtx_end; ++v) {
                        ImVec2 p = draw->VtxBuffer[v].pos;
                        float rx = cos_a * (p.x - textPos.x) - sin_a * (p.y - textPos.y) + textPos.x;
                        float ry = sin_a * (p.x - textPos.x) + cos_a * (p.y - textPos.y) + textPos.y;
                        draw->VtxBuffer[v].pos = ImVec2(rx, ry);
                    }
                }
            }
        }
    }

    if (select_tpl_roi) {
        float rx = float(roi[0]), ry = float(roi[1]), rw = float(roi[2]), rh = float(roi[3]);
        if (roi_type == 1) {
            float cx = rx + rw * 0.5f, cy = ry + rh * 0.5f;
            float rad = roi_angle * 3.14159265358979323846f / 180.f;
            float cos_a = std::cos(rad), sin_a = std::sin(rad);
            float hw = rw * 0.5f, hh = rh * 0.5f;
            ImVec2 rpts[4] = {
                point(cx + (-hw * cos_a + hh * sin_a), cy + (-hw * sin_a - hh * cos_a)),
                point(cx + ( hw * cos_a + hh * sin_a), cy + ( hw * sin_a - hh * cos_a)),
                point(cx + ( hw * cos_a - hh * sin_a), cy + ( hw * sin_a + hh * cos_a)),
                point(cx + (-hw * cos_a - hh * sin_a), cy + (-hw * sin_a + hh * cos_a))
            };
            draw->AddPolyline(rpts, 4, IM_COL32(255, 200, 0, 255), ImDrawFlags_Closed, 2.f);
            ImVec2 cw = point(cx, cy);
            ImVec2 top_mid_w = point(cx + hh * sin_a, cy - hh * cos_a);
            float sdx = top_mid_w.x - cw.x, sdy = top_mid_w.y - cw.y, slen = std::hypot(sdx, sdy);
            float ux = (slen > 1e-3f) ? (sdx / slen) : 0.f, uy = (slen > 1e-3f) ? (sdy / slen) : -1.f;
            ImVec2 rot_handle_w(top_mid_w.x + ux * 28.f, top_mid_w.y + uy * 28.f);
            draw->AddLine(top_mid_w, rot_handle_w, IM_COL32(255, 200, 0, 255), 1.8f);
            draw->AddCircleFilled(rot_handle_w, 5.f, IM_COL32(255, 215, 0, 255));
        } else {
            ImVec2 tl = point(rx, ry), br = point(rx + rw, ry + rh);
            draw->AddRectFilled(tl, br, IM_COL32(255, 255, 0, 30));
            draw->AddRect(tl, br, IM_COL32(255, 200, 0, 255), 0, 0, 2.f);
        }
    }

    draw->AddRect(origin, ImVec2(origin.x + size.x - 1, origin.y + size.y - 1), IM_COL32(74, 160, 64, 255));
    draw->PopClipRect();

    if (hovered && image_x >= 0 && image_y >= 0 && image_x < pixels.cols && image_y < pixels.rows) {
        int x = int(std::floor(image_x)), y = int(std::floor(image_y));
        ImGui::BeginTooltip();
        ImGui::Text("x: %.2f  y: %.2f | pixel [%d, %d]", image_x, image_y, x, y);
        unsigned gray_val = pixels.channels() == 1 ? pixels.at<unsigned char>(y, x) : pixels.at<cv::Vec3b>(y, x)[1];
        ImGui::Text("%s: %u", tr("Gray", "灰度值"), gray_val);
        ImGui::EndTooltip();
    }
    ImGui::EndChild();
}

void Client::drawMultiModelManager() {
    if (!show_multi_manager) return;
    ImGui::SetNextWindowSize(ImVec2(800, 460), ImGuiCond_FirstUseEver);
    const char* win_title = tr("Multi-Template Manager###MultiModelMgr", "多模板管理###MultiModelMgr");
    if (!ImGui::Begin(win_title, &show_multi_manager)) {
        ImGui::End();
        return;
    }

    int enabled_count = 0;
    for (const auto& m : models) if (m.enabled) enabled_count++;
    ImGui::Text(is_english ? "Total Templates: %zu  |  Enabled for Multi-Match: %d"
                           : "模板总数: %zu 个  |  参与多模板匹配: %d 个",
                models.size(), enabled_count);

    if (manager_row_selected.size() != models.size()) {
        manager_row_selected.assign(models.size(), 0);
    }

    float table_h = std::max(160.f, ImGui::GetContentRegionAvail().y - 110.f);
    if (ImGui::BeginTable("MultiModelTable", 7,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY,
                          ImVec2(0, table_h))) {
        ImGui::TableSetupColumn(tr("Match", "参与匹配"), ImGuiTableColumnFlags_WidthFixed, 68.f);
        ImGui::TableSetupColumn(tr("No.", "序号"), ImGuiTableColumnFlags_WidthFixed, 46.f);
        ImGui::TableSetupColumn(tr("Name", "模型名称"), ImGuiTableColumnFlags_WidthFixed, 130.f);
        ImGui::TableSetupColumn(tr("Size", "尺寸"), ImGuiTableColumnFlags_WidthFixed, 85.f);
        ImGui::TableSetupColumn(tr("Features", "特征点数"), ImGuiTableColumnFlags_WidthFixed, 72.f);
        ImGui::TableSetupColumn(tr("ID/Pyr", "ID/层数"), ImGuiTableColumnFlags_WidthFixed, 80.f);
        ImGui::TableSetupColumn(tr("Source Path", "来源路径"), ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableHeadersRow();

        for (int i = 0; i < int(models.size()); ++i) {
            auto& sm = models[i];
            ImGui::PushID(i);
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::Checkbox("##en", &sm.enabled);

            ImGui::TableSetColumnIndex(1);
            bool row_sel = (manager_selected_row == i) || (manager_row_selected[i] != 0);
            char idx_buf[32];
            std::snprintf(idx_buf, sizeof idx_buf, "%d", i + 1);
            if (ImGui::Selectable(idx_buf, row_sel, ImGuiSelectableFlags_AllowDoubleClick)) {
                if (!ImGui::GetIO().KeyCtrl) std::fill(manager_row_selected.begin(), manager_row_selected.end(), 0);
                manager_row_selected[i] = 1;
                manager_selected_row = i;
                if (ImGui::IsMouseDoubleClicked(0)) previewModel(i);
            }

            ImGui::TableSetColumnIndex(2);
            char name_buf[256]{};
            pathCopy(name_buf, sizeof name_buf, sm.name);
            ImGui::SetNextItemWidth(-1);
            if (ImGui::InputText("##name", name_buf, sizeof name_buf)) {
                sm.name = trimString(name_buf);
                if (sm.name.empty()) sm.name = "Model_" + std::to_string(i + 1);
            }

            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%d x %d", sm.width, sm.height);
            ImGui::TableSetColumnIndex(4);
            ImGui::Text("%zu", sm.num_features);
            ImGui::TableSetColumnIndex(5);
            ImGui::Text("%d / L%d", sm.create_params.template_id, sm.create_params.pyramid_levels);
            ImGui::TableSetColumnIndex(6);
            ImGui::TextUnformatted(sm.source_path.c_str());
            ImGui::PopID();
        }
        ImGui::EndTable();
    }

    ImGui::SetNextItemWidth(-250);
    ImGui::InputTextWithHint("##batch_paths",
                             tr("Enter ';' separated paths to batch create/load...", "输入 ';' 分隔的路径批量创建/加载…"),
                             batch_input_path, sizeof batch_input_path);
    ImGui::SameLine();
    if (ImGui::Button(tr("Add Images", "从路径创建"))) {
        for (const auto& p : splitPaths(batch_input_path)) addModelFromImage(p);
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("Load Models", "从路径加载"))) {
        for (const auto& p : splitPaths(batch_input_path)) addModelFromFile(p);
    }

    if (ImGui::Button(tr("Batch Create from Images...", "批量选择图像制作…"))) {
        for (const auto& f : openMultiFileDialog(false)) addModelFromImage(f);
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("Batch Load Models (.json/.bin)...", "批量加载模型(.json/.bin)…"))) {
        for (const auto& f : openMultiFileDialog(true)) addModelFromFile(f);
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("Select All", "全选"))) {
        for (auto& m : models) m.enabled = true;
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("Unselect All", "全不选"))) {
        for (auto& m : models) m.enabled = false;
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("Delete Selected", "删除选中"))) {
        if (manager_selected_row >= 0 && manager_selected_row < int(models.size())) {
            removeModelAt(manager_selected_row);
            manager_selected_row = active_model_idx;
        }
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("Clear All", "清空全部"))) {
        clearAllModels();
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("Close", "关闭"))) {
        show_multi_manager = false;
    }
    ImGui::End();
}

void Client::draw() {
    if (tab_request >= 0) {
        workflow = tab_request;
        tab_request = -1;
    }
    const auto* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8, 8));
    ImGui::Begin(tr("Shape Search", "形状搜索"), nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar);

    const float headerWidth = ImGui::GetContentRegionAvail().x;
    const ImVec2 header = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddRectFilled(header, ImVec2(header.x + headerWidth, header.y + 24), IM_COL32_WHITE);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(tr("Shape Search", "形状搜索"));
    const char* wmText = tr("Copyright: zhangnatha@qq.com", "版权: zhangnatha@qq.com");
    const float wmWidth = ImGui::CalcTextSize(wmText).x;
    const float langX = std::max(144.f, headerWidth - 76.f);
    const float wmX = std::max(130.f, std::min(langX - wmWidth - 14.f, headerWidth * 0.68f));
    ImGui::SameLine(wmX);
    ImGui::TextColored(ImVec4(0.48f, 0.51f, 0.57f, 0.85f), "%s", wmText);
    ImGui::SameLine(langX);
    if (ImGui::Button(is_english ? "EN / 中文###language" : "中文 / EN###language", ImVec2(76, 23))) {
        is_english = !is_english;
        if (window) {
            glfwSetWindowTitle(window, is_english ? "Shape Search" : (const char*)u8"形状搜索");
        }
    }

    for (int page = 0; page < 2; ++page) {
        if (page) ImGui::SameLine();
        const bool active = (workflow == page);
        if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(.81f, 1.f, .56f, 1.f));
        const char* label = page == 0 ? tr("Template Creation", "模板制作") : tr("Template Matching", "模板匹配");
        const std::string id = std::string(label) + (page == 0 ? "###creation" : "###matching");
        if (ImGui::Button(id.c_str(), ImVec2(144, 34)) && workflow != page) {
            workflow = page;
            roi_drag_mode = 0;
            search_roi_drag_mode = 0;
        }
        if (active) ImGui::PopStyleColor();
    }
    ImGui::Separator();

    const bool makingTemplate = (workflow == 0);
    if (!makingTemplate && !scene_folder_files.empty() && !ImGui::GetIO().WantTextInput) {
        if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) prevSceneImage();
        if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) nextSceneImage();
    }

    const float statusHeight = 26.f;
    const float workHeight = std::max(1.f, ImGui::GetContentRegionAvail().y - statusHeight - ImGui::GetStyle().ItemSpacing.y);
    const float panelWidth = std::min(510.f, std::max(420.f, headerWidth * 0.45f));

    const cv::Mat& raw_tpl_img = (show_template_features && template_display != 0 && !preview_image.empty())
        ? preview_image
        : tpl;
    cv::Mat tpl_disp_img;
    if (show_template_features && template_display == 2 && !preview_image.empty()) {
        tpl_disp_img = cv::Mat::zeros(preview_image.size(), CV_8UC1);
    } else {
        tpl_disp_img = raw_tpl_img;
    }
    if (!tpl_disp_img.empty() && !mask.empty() && mask.size() == tpl_disp_img.size() && preview_level == 0) {
        if (tpl_disp_img.channels() == 1) cv::cvtColor(tpl_disp_img, tpl_disp_img, cv::COLOR_GRAY2BGR);
        else tpl_disp_img = tpl_disp_img.clone();
        for (int y = 0; y < mask.rows; ++y) {
            const uchar* mp = mask.ptr<uchar>(y);
            cv::Vec3b* dst = tpl_disp_img.ptr<cv::Vec3b>(y);
            for (int x = 0; x < mask.cols; ++x) {
                if (mp[x] <= 127) {
                    dst[x][0] = uchar((dst[x][0] * 145 + 55 * 110) / 255);
                    dst[x][1] = uchar((dst[x][1] * 145 + 55 * 110) / 255);
                    dst[x][2] = uchar((dst[x][2] * 145 + 255 * 110) / 255);
                } else if (mp[x] == 254) {
                    dst[x][0] = uchar((dst[x][0] * 155 + 255 * 100) / 255);
                    dst[x][1] = uchar((dst[x][1] * 155 + 190 * 100) / 255);
                    dst[x][2] = uchar((dst[x][2] * 155 + 35 * 100) / 255);
                }
            }
        }
    }

    if (makingTemplate) upload(template_texture, tpl_disp_img);
    else upload(scene_texture, scene);

    auto drawBlueGroupBox = [&](const char* label, auto&& body, bool stretch_bottom = false) {
        auto* dl = ImGui::GetWindowDrawList();
        const float pad_x = 8.f;
        const float pad_bottom = 7.f;
        const float avail_w = std::max(24.f, ImGui::GetContentRegionAvail().x - 1.f);
        const float inner_w = std::max(1.f, avail_w - pad_x * 2.f);
        const ImVec2 start = ImGui::GetCursorScreenPos();
        const ImVec2 label_size = ImGui::CalcTextSize(label);
        const float border_top = std::floor(start.y + label_size.y * 0.5f);
        const float left = start.x;
        const float right = start.x + avail_w;

        const float title_x = left + 10.f;
        ImGui::SetCursorScreenPos(ImVec2(title_x, start.y));
        ImGui::TextUnformatted(label);

        const float content_top = start.y + label_size.y + 3.f;
        ImGui::SetCursorScreenPos(ImVec2(left + pad_x, content_top));
        ImGui::PushItemWidth(inner_w);
        ImGui::BeginGroup();
        body(inner_w);
        ImGui::EndGroup();
        ImGui::PopItemWidth();

        float bottom = ImGui::GetItemRectMax().y + pad_bottom;
        if (stretch_bottom) {
            const float avail_bottom = ImGui::GetCursorScreenPos().y + ImGui::GetContentRegionAvail().y - 2.f;
            if (avail_bottom > bottom) bottom = avail_bottom;
        }

        const ImU32 blue_col = IM_COL32(76, 108, 199, 255);
        const float gap_l = std::max(left, title_x - 4.f);
        const float gap_r = std::min(right, title_x + label_size.x + 4.f);
        const ImVec2 poly[6] = {
            ImVec2(gap_r, border_top),
            ImVec2(right, border_top),
            ImVec2(right, bottom),
            ImVec2(left, bottom),
            ImVec2(left, border_top),
            ImVec2(gap_l, border_top)
        };
        dl->AddPolyline(poly, 6, blue_col, ImDrawFlags_None, 1.0f);

        ImGui::SetCursorScreenPos(ImVec2(left, bottom));
        ImGui::Dummy(ImVec2(avail_w, stretch_bottom ? 0.f : 3.f));
    };

    auto modelPool = [&] {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(tr("Model:", "模板:"));
        ImGui::SameLine();
        std::string pool_preview;
        if (models.empty()) {
            pool_preview = tr("(No Template)", "(无模板)");
        } else if (active_model_idx >= 0 && active_model_idx < int(models.size())) {
            const auto& sm = models[active_model_idx];
            pool_preview = std::string(sm.enabled ? "[v] " : "[ ] ") +
                std::to_string(active_model_idx + 1) + ": " + sm.name +
                " (" + std::to_string(sm.num_features) + "pts)";
        }
        ImGui::SetNextItemWidth(150.f);
        if (ImGui::BeginCombo("##modelpool", pool_preview.c_str())) {
            for (int i = 0; i < int(models.size()); ++i) {
                const auto& sm = models[i];
                std::string item_txt = std::string(sm.enabled ? "[v] " : "[ ] ") +
                    std::to_string(i + 1) + ": " + sm.name +
                    " (" + std::to_string(sm.num_features) + "pts)";
                bool is_sel = (i == active_model_idx);
                if (ImGui::Selectable(item_txt.c_str(), is_sel)) previewModel(i);
                if (is_sel) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        bool cur_active = (active_model_idx >= 0 && active_model_idx < int(models.size()))
            ? models[active_model_idx].enabled
            : false;
        ImGui::BeginDisabled(models.empty());
        if (ImGui::Checkbox(tr("Match", "参与"), &cur_active)) {
            if (active_model_idx >= 0 && active_model_idx < int(models.size())) {
                models[active_model_idx].enabled = cur_active;
            }
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (makingTemplate) {
            if (ImGui::Button(tr("+Add", "+追加"))) appendTemplate();
            ImGui::SameLine();
        }
        ImGui::BeginDisabled(models.empty());
        if (ImGui::Button(tr("Del", "删除"))) {
            if (active_model_idx >= 0) removeModelAt(active_model_idx);
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button(tr("Manage...", "管理…"))) {
            show_multi_manager = true;
        }
    };

    ImGui::BeginChild("WorkflowControls", ImVec2(panelWidth, workHeight), ImGuiChildFlags_None);
    drawBlueGroupBox(makingTemplate ? tr("Template input", "模板图像") : tr("Test input", "待测图输入"), [&](float) {
        if (makingTemplate) {
            if (ImGui::Button(tr("Input image...", "选择图像…"))) {
                if (openFileDialog(template_path, sizeof template_path, false)) load(template_path, tpl);
            }
            if (!tpl.empty() && template_path[0] != 0) {
                ImGui::SameLine();
                ImGui::Text("%s (%dx%d)", fileNameOnly(template_path).c_str(), tpl.cols, tpl.rows);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", template_path);
            }
        } else {
            if (ImGui::Button(tr("Single Image", "单张图"))) {
                char picked[2048]{};
                if (openFileDialog(picked, sizeof picked, false)) {
                    loadSourceImage(picked);
                }
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("Folder", "文件夹"))) {
                char folder_buf[2048]{};
                if (openFolderDialog(folder_buf, sizeof folder_buf)) {
                    loadSceneFolder(folder_buf);
                }
            }
            ImGui::SameLine();
            bool has_folder = !scene_folder_files.empty();
            ImGui::BeginDisabled(!has_folder);
            if (ImGui::Button("<##prev_scene")) prevSceneImage();
            ImGui::SameLine();
            if (ImGui::Button(">##next_scene")) nextSceneImage();
            ImGui::EndDisabled();
            ImGui::SameLine();
            if (has_folder) {
                std::string cur_name = fileNameOnly(scene_folder_files[scene_folder_index]);
                ImGui::Text("[%zu/%zu] %s", scene_folder_index + 1, scene_folder_files.size(), cur_name.c_str());
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("%s", scene_folder_files[scene_folder_index].c_str());
                }
            } else if (!scene.empty() && scene_path[0] != 0) {
                ImGui::TextDisabled("%s %s", tr("[Single]", "[单张]"), fileNameOnly(scene_path).c_str());
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("%s", scene_path);
                }
            } else {
                ImGui::TextDisabled("%s", tr("[ 0 / 0 ] No folder loaded", "[ 0 / 0 ] 未选文件夹"));
            }
        }
    });

    if (makingTemplate) {
        drawBlueGroupBox(tr("Template conditions", "模板条件"), [&](float inner_w) {
            if (ImGui::BeginTable("CreateParamsGrid", 4,
                                  ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoSavedSettings,
                                  ImVec2(inner_w, 0.f))) {
                ImGui::TableSetupColumn("L1", ImGuiTableColumnFlags_WidthFixed, 92.f);
                ImGui::TableSetupColumn("V1", ImGuiTableColumnFlags_WidthStretch, 1.0f);
                ImGui::TableSetupColumn("L2", ImGuiTableColumnFlags_WidthFixed, 92.f);
                ImGui::TableSetupColumn("V2", ImGuiTableColumnFlags_WidthStretch, 1.0f);

                // 第 0 行：金字塔层数 | 模板 ID
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Pyramid", "金字塔层数"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f); integerInput("##pyr", creation.pyramid_levels, -1, 7);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tr("-1 = Auto, 0..7 = Fixed pyramid top level", "-1 = 自动计算层数，0..7 = 固定层数"));
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Template ID", "模板 ID"));
                ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.f); integerInput("##tid", creation.template_id, 1, 1000000);

                // 第 1 行：起始角度 | 终止角度
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Angle Start", "起始角度"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f); decimalInput1("##astart", creation.angle_start, -360.f, 360.f, 1.f);
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Angle End", "终止角度"));
                ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.f); decimalInput1("##aend", creation.angle_end, -360.f, 360.f, 1.f);

                // 第 2 行：角度步长 | 边缘提取方式
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Angle Step", "角度步长"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f); decimalInput3("##astep", creation.angle_step, 0.01f, 360.f, 0.5f);
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Edge Algo", "边缘算法"));
                ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.f);
                const char* edge_items = is_english
                    ? "Canny + Parabolic\0Devernay Subpixel\0Canny Pixel\0"
                    : "Canny+抛物线亚像素\0Devernay亚像素\0Canny像素级\0";
                ImGui::Combo("##edgemethod", &creation.edge_method, edge_items);

                // 第 3 行：低对比度阈值 | 高对比度阈值
                ImGui::TableNextRow();
                ImGui::BeginDisabled(creation.create_otsu != 0);
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Min Contrast", "最小对比度"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f); integerFloatInput("##clow", creation.contrast_low, 0, 255);
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Max Contrast", "最大对比度"));
                ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.f); integerFloatInput("##chigh", creation.contrast_high, 0, 255);
                ImGui::EndDisabled();

                // 第 4 行：Otsu 自动阈值 | 原点模式
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Otsu Auto", "Otsu阈值"));
                ImGui::TableSetColumnIndex(1);
                bool otsu = (creation.create_otsu != 0);
                if (ImGui::Checkbox(tr("Enable##otsu", "自动阈值##otsu"), &otsu)) creation.create_otsu = otsu ? 1 : 0;
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Origin", "坐标原点"));
                ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.f);
                const char* origin_items = is_english
                    ? "Image Center\0Domain Centroid\0"
                    : "图像中心\0有效域质心\0";
                ImGui::Combo("##originmode", &creation.origin_mode, origin_items);

                ImGui::EndTable();
            }
            if (ImGui::SmallButton(tr("Estimate Params from Image", "从图像自动估算参数"))) {
                autoSettings();
            }
        });

        drawBlueGroupBox(tr("Region and mask", "区域与蒙版"), [&](float) {
            if (ImGui::Checkbox("ROI", &roi_enabled)) {
                if (roi_enabled && !tpl.empty()) {
                    template_display = 0;
                    template_view.fit_pending = true;
                    if (roi[2] <= 4 || roi[3] <= 4 || roi[0] >= tpl.cols || roi[1] >= tpl.rows) {
                        roi[0] = std::max(0, tpl.cols / 4);
                        roi[1] = std::max(0, tpl.rows / 4);
                        roi[2] = std::max(10, tpl.cols / 2);
                        roi[3] = std::max(10, tpl.rows / 2);
                    }
                }
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(92.f);
            const char* roi_type_items = is_english ? "Rect\0Rotated Rect\0" : "标准矩形\0旋转矩形\0";
            if (ImGui::Combo("##roitype", &roi_type, roi_type_items)) {
                roi_enabled = true;
                template_display = 0;
                template_view.fit_pending = true;
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(tpl.empty() || !roi_enabled);
            if (ImGui::Button(tr("Save ROI Image...", "保存ROI原图…"))) saveRoiImage();
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("%s", tr("Save raw cropped template image inside drawn ROI",
                                           "保存 ROI 绘制框选后的原始模板图像"));
            }
            if (roi_enabled) {
                ImGui::SameLine();
                if (ImGui::Button(tr("Clear ROI", "清除ROI"))) clearRoi();
                if (roi_type == 1) {
                    if (ImGui::Button(tr("0 deg", "角度归零"))) resetRoiAngle();
                    ImGui::SameLine();
                    ImGui::TextDisabled("%.1f deg", roi_angle);
                }
            }

            if (ImGui::Checkbox(tr("Erase Features (Mask)", "特征擦除(蒙版)"), &mask_erase_mode)) {
                mask_painting = false;
                if (mask_erase_mode) {
                    mask_restore_mode = false;
                    if (preview_level != 0) {
                        preview_level = 0;
                        refreshFeatures();
                    }
                    const cv::Mat& cur_canvas = (show_template_features && template_display != 0 && !preview_image.empty())
                        ? preview_image
                        : tpl;
                    if (!cur_canvas.empty() && (mask.empty() || mask.size() != cur_canvas.size())) {
                        if (!mask.empty()) {
                            cv::Mat c_img, c_mask;
                            crop(c_img, c_mask);
                            if (!c_mask.empty() && c_mask.size() == cur_canvas.size()) mask = c_mask;
                            else cv::resize(mask, mask, cur_canvas.size(), 0, 0, cv::INTER_NEAREST);
                        } else {
                            mask = cv::Mat(cur_canvas.size(), CV_8UC1, cv::Scalar(255));
                        }
                    }
                }
            }
            if (mask_erase_mode) {
                ImGui::SameLine();
                const bool is_erasing = !mask_restore_mode;
                if (is_erasing) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.88f, 0.26f, 0.26f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.95f, 0.34f, 0.34f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.f, 1.f, 1.f, 1.f));
                }
                if (ImGui::Button(tr("Erase##mode", "擦除##mode"))) mask_restore_mode = false;
                if (is_erasing) ImGui::PopStyleColor(3);

                ImGui::SameLine();
                if (mask_restore_mode) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.12f, 0.58f, 0.88f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.18f, 0.66f, 0.96f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.f, 1.f, 1.f, 1.f));
                }
                if (ImGui::Button(tr("Un-erase##mode", "去擦除##mode"))) mask_restore_mode = true;
                if (mask_restore_mode) ImGui::PopStyleColor(3);

                ImGui::SameLine();
                ImGui::SetNextItemWidth(82.f);
                ImGui::SliderInt(tr("Radius##brush", "半径"), &mask_brush_radius, 2, 80);
            }

            if (ImGui::Button(tr("Load Mask...", "读取蒙版…"))) {
                if (openFileDialog(mask_path, sizeof mask_path, false)) loadMaskImage(mask_path);
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("Save Mask...", "保存蒙版…"))) {
                char save_p[2048]{};
                if (saveFileDialog(save_p, sizeof save_p, "mask.png", false)) saveMaskImage(save_p);
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("Clear Mask", "清除蒙版"))) clearMask();

            if (mask.empty()) {
                ImGui::TextColored(ImVec4(0.55f, 0.55f, 0.55f, 1.f), "%s",
                                   tr("Mask: None (All features preserved)", "蒙版: 未启用 (全选特征)"));
            } else {
                int erased = mask.cols * mask.rows - cv::countNonZero(mask);
                ImGui::TextColored(ImVec4(0.15f, 0.68f, 0.18f, 1.f),
                                   is_english ? "Mask: Active (%dx%d, erased %d px)"
                                              : "蒙版: 已启用 (%dx%d, 擦除 %d 像素)",
                                   mask.cols, mask.rows, erased);
            }
        });

        drawBlueGroupBox(tr("Registered models", "已登记模型"), [&](float) {
            if (ImGui::Button(tr("Create Model", "创建模板"))) {
                create();
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("Load Model", "加载模板"))) {
                auto files = openMultiFileDialog(true);
                if (files.empty() && openFileDialog(model_path, sizeof model_path, true)) {
                    files.push_back(model_path);
                }
                int ok_cnt = 0;
                for (const auto& f : files) if (addModelFromFile(f)) ok_cnt++;
                if (ok_cnt > 0) {
                    status = is_english
                        ? ("Loaded " + std::to_string(ok_cnt) + " model(s)")
                        : ("已加载 " + std::to_string(ok_cnt) + " 个模板模型");
                }
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("Save JSON", "保存JSON"))) {
                if (!model) {
                    status = tr("No model available to save.", "没有可保存的模板模型。");
                } else {
                    std::string def = (active_model_idx >= 0 && active_model_idx < int(models.size()))
                        ? (models[active_model_idx].name + ".json")
                        : "model.json";
                    if (saveFileDialog(model_path, sizeof model_path, def.c_str(), true) &&
                        check(tm_model_write(model, model_path))) {
                        status = std::string(tr("Saved JSON model: ", "已保存 JSON 模板: ")) + model_path;
                    }
                }
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("Save BIN", "保存BIN"))) {
                if (!model) {
                    status = tr("No model available to save.", "没有可保存的模板模型。");
                } else {
                    std::string def = (active_model_idx >= 0 && active_model_idx < int(models.size()))
                        ? (models[active_model_idx].name + ".bin")
                        : "model.bin";
                    if (saveFileDialog(model_path, sizeof model_path, def.c_str(), true) &&
                        check(tm_model_write(model, model_path))) {
                        status = std::string(tr("Saved BIN model: ", "已保存 BIN 模板: ")) + model_path;
                    }
                }
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("Clear Models", "清除模板"))) clearAllModels();

            modelPool();
        });
    } else {
        drawBlueGroupBox(tr("Matching conditions", "匹配条件"), [&](float inner_w) {
            if (ImGui::BeginTable("FindParamsGrid", 4,
                                  ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoSavedSettings,
                                  ImVec2(inner_w, 0.f))) {
                ImGui::TableSetupColumn("FL1", ImGuiTableColumnFlags_WidthFixed, 92.f);
                ImGui::TableSetupColumn("FV1", ImGuiTableColumnFlags_WidthStretch, 1.0f);
                ImGui::TableSetupColumn("FL2", ImGuiTableColumnFlags_WidthFixed, 92.f);
                ImGui::TableSetupColumn("FV2", ImGuiTableColumnFlags_WidthStretch, 1.0f);

                // 第 0 行：起始角度 | 终止角度
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Angle Start", "起始角度"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f); decimalInput1("##fastart", finding.angle_start, -360.f, 360.f, 1.f);
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Angle End", "终止角度"));
                ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.f); decimalInput1("##faend", finding.angle_end, -360.f, 360.f, 1.f);

                // 第 1 行：最低得分 | 最大重叠率
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Min Score", "最小得分"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f); decimalInput3("##fscore", finding.min_score, 0.0f, 1.0f, 0.05f);
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding();
                if (ImGui::Checkbox(tr("Overlap Judge", "重叠判定"), &overlay_judge)) annotate();
                ImGui::TableSetColumnIndex(3);
                if (!overlay_judge) ImGui::BeginDisabled();
                ImGui::SetNextItemWidth(-1.f);
                if (decimalInput3("##fover", finding.max_overlap, 0.0f, 1.0f, 0.05f)) annotate();
                if (!overlay_judge) ImGui::EndDisabled();

                // 第 2 行：目标数量 | 贪婪度
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Target Count", "目标数量"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f); integerInput("##flimit", finding.max_matches, 1, 10000);
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Greediness", "贪婪度"));
                ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.f); decimalInput3("##fgreed", finding.greediness, 0.0f, 1.0f, 0.05f);

                // 第 3 行：搜索层数 | 最小对比度
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Search Lv", "搜索层数"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f); integerInput("##flv", finding.find_levels, -1, 7);
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Min Contrast", "搜索对比度"));
                ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.f); integerInput("##fmcon", finding.min_contrast, 0, 255);

                // 第 4 行：最小缩放 | 最大缩放
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Scale Min", "最小尺度"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f); decimalInput3("##fsmin", finding.scale_min, 0.05f, 10.0f, 0.05f);
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Scale Max", "最大尺度"));
                ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.f); decimalInput3("##fsmax", finding.scale_max, 0.05f, 10.0f, 0.05f);

                // 第 5 行：缩放步长 | 最小可见比例
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Scale Step", "尺度步长"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f); decimalInput3("##fsstep", finding.scale_step, 0.001f, 5.0f, 0.02f);
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Min Visible", "最小可见度"));
                ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.f); decimalInput3("##fvis", finding.min_visible_ratio, 0.0f, 1.0f, 0.05f);

                // 第 6 行：极性度量 | 按 Y 坐标排序
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Metric", "匹配度量"));
                ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.f);
                const char* m_items = is_english
                    ? "Use Polarity\0Ignore Local\0Ignore Global\0"
                    : "使用极性\0忽略局部极性\0忽略全局极性\0";
                ImGui::Combo("##fmetric", &finding.metric, m_items);
                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Sort by Y", "按Y排序"));
                ImGui::TableSetColumnIndex(3);
                bool sortY = (finding.sort_by_y != 0);
                if (ImGui::Checkbox(tr("Enable##sorty", "启用##sorty"), &sortY)) finding.sort_by_y = sortY ? 1 : 0;

                // 第 7 行：亚像素精细化 | AVX2 SIMD 加速与搜索 ROI
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("Subpixel", "亚像素精修"));
                ImGui::TableSetColumnIndex(1);
                bool sub = (finding.subpixel_mode != 0);
                if (ImGui::Checkbox(tr("Enable##sub", "开启##sub"), &sub)) finding.subpixel_mode = sub ? 1 : 0;

                ImGui::TableSetColumnIndex(2); ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted(tr("AVX2 / ROI", "SIMD/选区"));
                ImGui::TableSetColumnIndex(3);
                bool simdAvail = (tm_simd_available() != 0);
                bool simd = (finding.use_simd != 0 && simdAvail);
                ImGui::BeginDisabled(!simdAvail);
                if (ImGui::Checkbox("AVX2", &simd)) finding.use_simd = simd ? 1 : 0;
                ImGui::EndDisabled();
                ImGui::SameLine();
                bool sroi = (finding.roi_enabled != 0);
                if (ImGui::Checkbox("ROI##sroi", &sroi)) {
                    finding.roi_enabled = sroi ? 1 : 0;
                    if (sroi && !scene.empty() && (finding.roi_w <= 0 || finding.roi_h <= 0)) {
                        finding.roi_x = scene.cols / 8;
                        finding.roi_y = scene.rows / 8;
                        finding.roi_w = scene.cols * 3 / 4;
                        finding.roi_h = scene.rows * 3 / 4;
                    }
                }

                ImGui::EndTable();
            }

            if (ImGui::Button(tr("Single Model Match", "单模板匹配"))) match();
            ImGui::SameLine();
            if (ImGui::Button(tr("Multi Model Match", "多模板匹配"))) multiMatch();
            ImGui::SameLine();
            if (ImGui::Button(tr("Clear Results", "清空结果"))) clearResults();
            ImGui::SameLine();
            if (ImGui::Button(tr("Export...", "导出…"))) {
                if (output_path[0] == 0) pathCopy(output_path, sizeof output_path, "result.png");
                if (csv_path[0] == 0) pathCopy(csv_path, sizeof csv_path, "result.csv");
                save(output_path, csv_path);
            }
        });

        drawBlueGroupBox(tr("Active models", "匹配模型"), [&](float) {
            modelPool();
        });

        drawBlueGroupBox(tr("Results", "匹配结果"), [&](float inner_w) {
            ImGui::Text("%s %zu   |   %.2f ms", tr("Matches", "匹配数"), rows.size(), match_ms);
            const float table_h = std::max(90.f, ImGui::GetContentRegionAvail().y - 8.f);
            if (ImGui::BeginTable("matches", 8,
                                  ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                                  ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX |
                                  ImGuiTableFlags_SizingFixedFit,
                                  ImVec2(inner_w, table_h), 520.f)) {
                const char* headers_en[] = {"#", "Model", "X", "Y", "Angle", "Scale", "Visible", "Score"};
                const char* headers_zh[] = {"序号", "模型", "X坐标", "Y坐标", "角度", "尺度", "可见度", "得分"};
                for (int col = 0; col < 8; ++col) {
                    ImGui::TableSetupColumn(is_english ? headers_en[col] : headers_zh[col],
                                            ImGuiTableColumnFlags_WidthFixed,
                                            col == 0 ? 30.f : col == 1 ? 68.f : 58.f);
                }
                ImGui::TableSetupScrollFreeze(1, 1);
                ImGui::TableHeadersRow();
                for (size_t i = 0; i < rows.size(); ++i) {
                    const auto& row = rows[i];
                    int p_idx = (i < row_pool_indices.size()) ? row_pool_indices[i] : active_model_idx;
                    std::string m_name = (p_idx >= 0 && p_idx < int(models.size())) ? models[p_idx].name : "-";
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    char rlabel[32];
                    std::snprintf(rlabel, sizeof rlabel, "%zu", i + 1);
                    if (ImGui::Selectable(rlabel, int(i) == selected_match_row, ImGuiSelectableFlags_SpanAllColumns)) {
                        selected_match_row = int(i);
                    }
                    ImGui::TableSetColumnIndex(1); ImGui::TextUnformatted(m_name.c_str());
                    ImGui::TableSetColumnIndex(2); ImGui::Text("%.2f", row.x);
                    ImGui::TableSetColumnIndex(3); ImGui::Text("%.2f", row.y);
                    ImGui::TableSetColumnIndex(4); ImGui::Text("%.2f", row.angle_deg);
                    ImGui::TableSetColumnIndex(5); ImGui::Text("%.3f", row.scale_x);
                    ImGui::TableSetColumnIndex(6); ImGui::Text("%.2f", row.visible_ratio);
                    ImGui::TableSetColumnIndex(7); ImGui::Text("%.4f", row.score);
                }
                ImGui::EndTable();
            }
        }, true);
    }
    ImGui::EndChild();

    ImGui::SameLine();
    ImGui::BeginChild("WorkflowPreview", ImVec2(0, workHeight));
    const float footerHeight = 165.f;
    const float canvasHeight = std::max(1.f, ImGui::GetContentRegionAvail().y - footerHeight - ImGui::GetStyle().ItemSpacing.y);
    const auto& pixels = makingTemplate ? tpl_disp_img : scene;
    const auto texture = makingTemplate ? template_texture : scene_texture;

    ImGui::BeginChild("MainPreview", ImVec2(0, canvasHeight), ImGuiChildFlags_Borders);
    if (makingTemplate) imageView("Template / model features", "模板 / 特征预览", texture, pixels, true, template_view);
    else imageView("Scene / results", "待测图 / 匹配预览", texture, pixels, false, scene_view);
    ImGui::EndChild();

    const float dispSettingsWidth = 350.f;
    const float availFooterWidth = ImGui::GetContentRegionAvail().x;
    const float thumbWidth = std::max(120.f, availFooterWidth - dispSettingsWidth - ImGui::GetStyle().ItemSpacing.x);

    ImGui::BeginChild("Thumbnail", ImVec2(thumbWidth, footerHeight), ImGuiChildFlags_Borders);
    const ImVec2 thumb = ImGui::GetContentRegionAvail();
    const ImVec2 start = ImGui::GetCursorScreenPos();
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(start, ImVec2(start.x + thumb.x, start.y + thumb.y), IM_COL32(24, 24, 24, 255));
    if (!pixels.empty() && thumb.x > 0 && thumb.y > 0) {
        const float scale = std::min(thumb.x / pixels.cols, thumb.y / pixels.rows);
        const ImVec2 size(pixels.cols * scale, pixels.rows * scale);
        ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + (thumb.x - size.x) * 0.5f,
                                   ImGui::GetCursorPosY() + (thumb.y - size.y) * 0.5f));
        const ImVec2 imageStart = ImGui::GetCursorScreenPos();
        ImGui::Image((ImTextureID)(intptr_t)texture, size);
        const auto& view = makingTemplate ? template_view : scene_view;
        const auto mapX = [&](double x) { return imageStart.x + std::max(0.0, std::min(double(pixels.cols), x)) * scale; };
        const auto mapY = [&](double y) { return imageStart.y + std::max(0.0, std::min(double(pixels.rows), y)) * scale; };
        draw->AddRect(ImVec2(float(mapX(view.imageX(0))), float(mapY(view.imageY(0)))),
                      ImVec2(float(mapX(view.imageX(view.canvas_width))), float(mapY(view.imageY(view.canvas_height)))),
                      IM_COL32(224, 67, 67, 255));
    }
    draw->AddRect(start, ImVec2(start.x + thumb.x, start.y + thumb.y), IM_COL32(200, 66, 66, 255));
    ImGui::EndChild();

    ImGui::SameLine();
    ImGui::BeginChild("DisplaySettings", ImVec2(0, footerHeight), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    drawBlueGroupBox(tr("Display settings", "显示设置"), [&](float inner_w) {
        if (makingTemplate) {
            if (!show_template_features || !model) {
                ImGui::TextDisabled("%s", tr("Features: (Create/Load Model)", "模型特征: (创建或加载模板显示)"));
            } else {
                const char* choices = tr("Input image\0Model features\0Features only\0",
                                         "原图\0模板特征\0仅显示特征\0");
                ImGui::SetNextItemWidth(inner_w * 0.58f);
                if (ImGui::Combo("##tpl-disp", &template_display, choices)) template_view.fit_pending = true;
                ImGui::SameLine();
                int maxLv = std::max(1, int(tm_model_level_count(model)));
                ImGui::SetNextItemWidth(-1.f);
                char lv_label[32];
                std::snprintf(lv_label, sizeof lv_label, "L%d/%d", preview_level, maxLv - 1);
                if (ImGui::BeginCombo("##pyrlv", lv_label)) {
                    for (int lv = 0; lv < maxLv; ++lv) {
                        char item[16];
                        std::snprintf(item, sizeof item, "L%d", lv);
                        if (ImGui::Selectable(item, preview_level == lv)) {
                            preview_level = lv;
                            refreshFeatures();
                            template_view.fit_pending = true;
                        }
                    }
                    ImGui::EndCombo();
                }
            }
        } else {
            ImGui::SetNextItemWidth(inner_w);
            const char* disp_items = is_english
                ? "All\0Contour only\0Boxes only\0Cross & Score\0Custom\0"
                : "全部显示\0仅特征轮廓\0仅包围盒\0十字与得分\0自定义\0";
            if (ImGui::Combo("##disp_preset", &display_preset, disp_items)) {
                if (display_preset == 0) {
                    show_bounding_box = true;
                    show_min_envelope = true;
                    show_overlap_box = true;
                    show_features = true;
                    show_cross_axes = true;
                    show_match_index = true;
                    show_match_score = true;
                } else if (display_preset == 1) {
                    show_bounding_box = false;
                    show_min_envelope = false;
                    show_overlap_box = false;
                    show_features = true;
                    show_cross_axes = false;
                    show_match_index = false;
                    show_match_score = false;
                } else if (display_preset == 2) {
                    show_bounding_box = true;
                    show_min_envelope = true;
                    show_overlap_box = true;
                    show_features = false;
                    show_cross_axes = false;
                    show_match_index = true;
                    show_match_score = false;
                } else if (display_preset == 3) {
                    show_bounding_box = false;
                    show_min_envelope = false;
                    show_overlap_box = false;
                    show_features = false;
                    show_cross_axes = true;
                    show_match_index = true;
                    show_match_score = true;
                }
                display = display_preset;
                annotate();
            }

            auto toggle = [&](const char* label, bool* var) {
                if (ImGui::Checkbox(label, var)) {
                    display_preset = 4; // 自定义预设
                    annotate();
                }
            };

            if (ImGui::BeginTable("DispTbl", 2, ImGuiTableFlags_None)) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); toggle(tr("Bounding Box", "模板包围盒"), &show_bounding_box);
                ImGui::TableSetColumnIndex(1); toggle(tr("Min Envelope", "最小外包络"), &show_min_envelope);

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); toggle(tr("Overlap Box", "重叠判定框"), &show_overlap_box);
                ImGui::TableSetColumnIndex(1); toggle(tr("Feature Pts", "特征轮廓点"), &show_features);

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); toggle(tr("Axes/Cross", "坐标十字轴"), &show_cross_axes);
                ImGui::TableSetColumnIndex(1); toggle(tr("Match Index", "目标匹配号"), &show_match_index);

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); toggle(tr("Match Score", "匹配得分值"), &show_match_score);
                ImGui::TableSetColumnIndex(1);
                ImGui::EndTable();
            }
        }
        ImGui::Checkbox(tr("Smooth image", "平滑显示"), &smooth);
        ImGui::SameLine();
        ImGui::Checkbox(tr("Pixel grid", "像素网格"), &pixel_grid);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(65.f);
        int lw = line_width;
        if (ImGui::SliderInt(tr("Line Width", "线宽"), &lw, 1, 4)) {
            line_width = lw;
            annotate();
        }
    }, true);
    ImGui::EndChild();
    ImGui::EndChild();

    ImGui::BeginChild("Status", ImVec2(0, statusHeight), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
    ImGui::TextUnformatted(status.c_str());
    ImGui::EndChild();

    if (show_save_roi_modal) {
        ImGui::OpenPopup("##SaveRoiModal");
        ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        ImGui::SetNextWindowSize(ImVec2(540, 0), ImGuiCond_Always);
        if (ImGui::BeginPopupModal("##SaveRoiModal", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted(tr("Save raw ROI template image (.png / .bmp / .jpg):",
                                      "保存 ROI 绘制后的原始模板图像 (.png / .bmp / .jpg):"));
            ImGui::SetNextItemWidth(-1.f);
            if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
            bool enter = ImGui::InputText("##roi_save_path", roi_save_path, sizeof roi_save_path,
                                          ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
            if ((ImGui::Button(tr("Save", "保存"), ImVec2(86, 28)) || enter) && roi_save_path[0] != 0) {
                if (saveRoiImageTo(roi_save_path)) {
                    show_save_roi_modal = false;
                    ImGui::CloseCurrentPopup();
                }
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("Cancel", "取消"), ImVec2(86, 28)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                show_save_roi_modal = false;
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    }

    ImGui::End();
    ImGui::PopStyleVar();
    drawMultiModelManager();
}
